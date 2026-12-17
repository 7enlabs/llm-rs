//! Small agent loop and verifier interfaces for agentic RL/eval.
//!
//! The environment returns an observation after each action; a policy maps the
//! latest observation to the next action. Verifiers turn an answer or transcript
//! into a three-state verdict so eval and RL can use the same contract.

use crate::quality;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Thin,
    Fail,
}

impl Verdict {
    pub fn parse(line: &str) -> Option<Self> {
        match line.trim().to_ascii_uppercase().as_str() {
            "PASS" => Some(Self::Pass),
            "THIN" => Some(Self::Thin),
            "FAIL" => Some(Self::Fail),
            _ => None,
        }
    }
}

pub trait Verifier {
    fn verify(&self, answer: &str) -> Verdict;
}

/// Substring verifier using the same normalisation as `quality::passes`.
pub struct ContainsVerifier {
    pub expected: Vec<String>,
}

impl ContainsVerifier {
    pub fn new(terms: &[&str]) -> Self {
        Self {
            expected: terms
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
        }
    }
}

impl Verifier for ContainsVerifier {
    fn verify(&self, answer: &str) -> Verdict {
        if self.expected.is_empty() {
            return Verdict::Fail;
        }
        let terms: Vec<&str> = self.expected.iter().map(String::as_str).collect();
        if quality::passes(answer, &terms) {
            Verdict::Pass
        } else {
            Verdict::Fail
        }
    }
}

/// Run an external checker with the answer on stdin; exit 0 is Pass.
pub struct CommandVerifier {
    pub program: String,
    pub args: Vec<String>,
    pub timeout: Duration,
}

impl CommandVerifier {
    pub fn new(program: &str, args: &[&str]) -> Self {
        Self {
            program: program.to_string(),
            args: args.iter().map(|s| s.to_string()).collect(),
            timeout: Duration::from_secs(30),
        }
    }
}

impl Verifier for CommandVerifier {
    fn verify(&self, answer: &str) -> Verdict {
        let mut child = match Command::new(&self.program)
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => c,
            Err(_) => return Verdict::Fail,
        };
        if let Some(mut stdin) = child.stdin.take() {
            if stdin.write_all(answer.as_bytes()).is_err() {
                let _ = child.kill();
                let _ = child.wait();
                return Verdict::Fail;
            }
        }
        let deadline = Instant::now() + self.timeout;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    return if status.success() {
                        Verdict::Pass
                    } else {
                        Verdict::Fail
                    };
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Verdict::Fail;
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    pub text: String,
    pub done: bool,
    pub reward: f32,
}

pub trait Environment {
    fn reset(&mut self, task: &str);
    fn step(&mut self, action: &str) -> Observation;
}

#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub action: String,
    pub observation: String,
    pub reward: f32,
    pub done: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Rollout {
    pub steps: Vec<Step>,
    pub reward: f32,
}

/// Run a policy for at most `max_steps`, stopping when the environment reports done.
pub fn rollout<E, P>(env: &mut E, task: &str, mut policy: P, max_steps: usize) -> Rollout
where
    E: Environment,
    P: FnMut(&str) -> String,
{
    env.reset(task);
    let mut steps = Vec::new();
    let mut reward = 0.0f32;
    let mut observation = String::new();
    for _ in 0..max_steps {
        let action = policy(&observation);
        let out = env.step(&action);
        reward += out.reward;
        steps.push(Step {
            action,
            observation: out.text.clone(),
            reward: out.reward,
            done: out.done,
        });
        observation = out.text;
        if out.done {
            break;
        }
    }
    Rollout { steps, reward }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Counter {
        limit: usize,
        count: usize,
    }

    impl Environment for Counter {
        fn reset(&mut self, _task: &str) {
            self.count = 0;
        }

        fn step(&mut self, action: &str) -> Observation {
            self.count += 1;
            let done = action == "stop" || self.count >= self.limit;
            Observation {
                text: format!("seen {action}"),
                done,
                reward: if action == "stop" { 1.0 } else { 0.0 },
            }
        }
    }

    #[test]
    fn contains_verifier_uses_the_shared_scorer() {
        let v = ContainsVerifier::new(&["paris", "hà nội"]);
        assert_eq!(v.verify("The answer is Paris."), Verdict::Pass);
        assert_eq!(v.verify("I do not know"), Verdict::Fail);
        assert_eq!(ContainsVerifier::new(&[]).verify("anything"), Verdict::Fail);
        assert_eq!(Verdict::parse("thin"), Some(Verdict::Thin));
        assert_eq!(Verdict::parse("maybe"), None);
    }

    #[test]
    fn rollout_stops_on_done_and_respects_max_steps() {
        let mut env = Counter {
            limit: 10,
            count: 0,
        };
        let r = rollout(&mut env, "task", |_| "stop".to_string(), 5);
        assert_eq!(r.steps.len(), 1);
        assert_eq!(r.reward, 1.0);
        assert!(r.steps[0].done);

        let mut env = Counter { limit: 3, count: 0 };
        let r = rollout(&mut env, "task", |_| "next".to_string(), 10);
        assert_eq!(r.steps.len(), 3);
        assert!(r.steps.last().unwrap().done);
    }

    #[cfg(unix)]
    #[test]
    fn command_verifier_reads_the_exit_code() {
        let pass = CommandVerifier::new("sh", &["-c", "grep -q PASS"]);
        assert_eq!(pass.verify("PASS"), Verdict::Pass);
        assert_eq!(pass.verify("FAIL"), Verdict::Fail);
        let missing = CommandVerifier::new("definitely-not-a-command-xyz", &[]);
        assert_eq!(missing.verify("x"), Verdict::Fail);
        let mut slow = CommandVerifier::new("sh", &["-c", "sleep 5"]);
        slow.timeout = Duration::from_millis(20);
        assert_eq!(slow.verify("x"), Verdict::Fail);
    }
}

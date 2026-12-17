//! Agentic RL/eval primitives: local workspace sandbox, verifier command,
//! multi-turn rollout and episode cache.
//!
//! `LocalSandbox` is a workspace boundary (relative paths only, cwd fixed), not
//! a security sandbox. Use container/VM isolation for untrusted models.

use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Debug, Clone, PartialEq)]
pub struct CommandResult {
    pub success: bool,
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

pub struct LocalSandbox {
    pub root: PathBuf,
}

impl LocalSandbox {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn resolve(&self, rel: &str) -> Result<PathBuf, String> {
        let p = Path::new(rel);
        if p.is_absolute() {
            return Err(format!("absolute path refused: {rel}"));
        }
        for c in p.components() {
            match c {
                Component::Normal(_) | Component::CurDir => {}
                _ => return Err(format!("path traversal refused: {rel}")),
            }
        }
        Ok(self.root.join(p))
    }

    pub fn write(&self, rel: &str, content: &str) -> Result<(), String> {
        let path = self.resolve(rel)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {rel}: {e}"))?;
        }
        std::fs::write(&path, content).map_err(|e| format!("write {rel}: {e}"))
    }

    pub fn read(&self, rel: &str) -> Result<String, String> {
        let path = self.resolve(rel)?;
        std::fs::read_to_string(&path).map_err(|e| format!("read {rel}: {e}"))
    }

    /// Run one verifier/tool command in the workspace and capture its output.
    pub fn run(&self, program: &str, args: &[&str]) -> Result<CommandResult, String> {
        let out = Command::new(program)
            .args(args)
            .current_dir(&self.root)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("run {program}: {e}"))?;
        Ok(CommandResult {
            success: out.status.success(),
            code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).trim_end().to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).trim_end().to_string(),
        })
    }

    /// A verifier command passes iff it exits zero.
    pub fn verify(&self, program: &str, args: &[&str]) -> Result<bool, String> {
        Ok(self.run(program, args)?.success)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    pub text: String,
    pub done: bool,
    pub reward: f32,
}

pub trait AgentEnvironment {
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
pub struct Episode {
    pub task: String,
    pub steps: Vec<Step>,
    pub reward: f32,
}

/// Run a policy for at most `max_steps`, stopping when the environment is done.
pub fn rollout<E, P>(env: &mut E, task: &str, mut policy: P, max_steps: usize) -> Episode
where
    E: AgentEnvironment,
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
    Episode {
        task: task.to_string(),
        steps,
        reward,
    }
}

pub const MAGIC: &[u8; 10] = b"LLMAGENT1\n";

pub fn encode_episodes(episodes: &[Episode]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    for ep in episodes {
        out.extend_from_slice(&(ep.task.len() as u32).to_le_bytes());
        out.extend_from_slice(ep.task.as_bytes());
        out.extend_from_slice(&(ep.steps.len() as u32).to_le_bytes());
        for s in &ep.steps {
            for text in [&s.action, &s.observation] {
                out.extend_from_slice(&(text.len() as u32).to_le_bytes());
                out.extend_from_slice(text.as_bytes());
            }
            out.extend_from_slice(&s.reward.to_le_bytes());
            out.push(u8::from(s.done));
        }
        out.extend_from_slice(&ep.reward.to_le_bytes());
    }
    out.extend_from_slice(&(episodes.len() as u64).to_le_bytes());
    out
}

fn take<'a>(b: &'a [u8], at: &mut usize, n: usize) -> Result<&'a [u8], String> {
    if *at + n > b.len() {
        return Err(format!(
            "episode cache ends at {} needing {n} bytes",
            b.len()
        ));
    }
    let s = &b[*at..*at + n];
    *at += n;
    Ok(s)
}

fn u32_at(b: &[u8], at: &mut usize) -> Result<u32, String> {
    let s = take(b, at, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn f32_at(b: &[u8], at: &mut usize) -> Result<f32, String> {
    let s = take(b, at, 4)?;
    Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn string_at(b: &[u8], at: &mut usize) -> Result<String, String> {
    let n = u32_at(b, at)? as usize;
    let s = take(b, at, n)?;
    String::from_utf8(s.to_vec()).map_err(|e| format!("episode cache utf8: {e}"))
}

pub fn decode_episodes(bytes: &[u8]) -> Result<Vec<Episode>, String> {
    if bytes.len() < MAGIC.len() + 8 || &bytes[..MAGIC.len()] != MAGIC {
        return Err("not an llm-agent cache (bad magic)".into());
    }
    let body_end = bytes.len() - 8;
    let mut at = MAGIC.len();
    let mut out = Vec::new();
    while at < body_end {
        let task = string_at(bytes, &mut at)?;
        let n = u32_at(bytes, &mut at)? as usize;
        if n > body_end.saturating_sub(at) / 13 {
            return Err("episode cache step count runs past footer".into());
        }
        let mut steps = Vec::with_capacity(n);
        for _ in 0..n {
            let action = string_at(bytes, &mut at)?;
            let observation = string_at(bytes, &mut at)?;
            let reward = f32_at(bytes, &mut at)?;
            let done = take(bytes, &mut at, 1)?[0] != 0;
            if !reward.is_finite() {
                return Err("episode cache has non-finite reward".into());
            }
            steps.push(Step {
                action,
                observation,
                reward,
                done,
            });
        }
        let reward = f32_at(bytes, &mut at)?;
        if !reward.is_finite() {
            return Err("episode cache has non-finite total reward".into());
        }
        if at > body_end {
            return Err("episode cache record runs past footer".into());
        }
        out.push(Episode {
            task,
            steps,
            reward,
        });
    }
    let mut foot = body_end;
    let mut cb = [0u8; 8];
    cb.copy_from_slice(take(bytes, &mut foot, 8)?);
    let count = u64::from_le_bytes(cb);
    if count != out.len() as u64 {
        return Err(format!(
            "episode cache footer says {count}, body holds {}",
            out.len()
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Echo {
        task: String,
    }

    impl AgentEnvironment for Echo {
        fn reset(&mut self, task: &str) {
            self.task = task.to_string();
        }

        fn step(&mut self, action: &str) -> Observation {
            let done = action == "submit";
            Observation {
                text: format!("{} -> {}", self.task, action),
                done,
                reward: if done { 1.0 } else { 0.0 },
            }
        }
    }

    #[test]
    fn rollout_and_cache_round_trip() {
        let mut env = Echo {
            task: String::new(),
        };
        let ep = rollout(
            &mut env,
            "fix bug",
            |obs| {
                if obs.is_empty() {
                    "read".into()
                } else {
                    "submit".into()
                }
            },
            5,
        );
        assert_eq!(ep.steps.len(), 2);
        assert_eq!(ep.reward, 1.0);
        assert!(ep.steps[1].done);
        let bytes = encode_episodes(std::slice::from_ref(&ep));
        assert_eq!(decode_episodes(&bytes).unwrap(), vec![ep]);
        assert!(decode_episodes(&bytes[..bytes.len() - 1]).is_err());
        assert!(decode_episodes(b"garbage").is_err());
        let mut huge = Vec::new();
        huge.extend_from_slice(MAGIC);
        huge.extend_from_slice(&0u32.to_le_bytes());
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        huge.extend_from_slice(&0u64.to_le_bytes());
        assert!(decode_episodes(&huge).is_err());
    }

    #[test]
    fn local_sandbox_refuses_traversal_before_touching_disk() {
        let sb = LocalSandbox::new("/definitely/not/a/real/dir");
        assert!(sb.resolve("../escape").is_err());
        assert!(sb.resolve("/etc/passwd").is_err());
        assert!(sb.resolve("nested/file.rs").is_ok());
    }
}

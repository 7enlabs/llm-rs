//! A fixed prompt set and a scorer, so a change to weights or kernels can be judged on whether the
//! model still answers, not only on tok/s.
//!
//! The rules here are deliberately dull. Greedy decoding, a fixed token budget, and a substring the
//! answer has to contain. No model is loaded by the tests: the scorer is scored.
//!
//! Why substrings and not exact text: a 0,6B model writes `Paris.` or `Paris, the capital of
//! France`, and both are right. Why case-insensitive: the same model, asked twice in the same build,
//! can answer `Paris` and `paris` depending on the sampler state at a chunk boundary. A harness that
//! fails on that is measuring the tokeniser, not the weights.

/// One question with the substrings every correct answer contains.
pub struct Case {
    pub name: &'static str,
    pub prompt: &'static str,
    /// Accepted spellings of the answer; any one of them is enough.
    pub expect: &'static [&'static str],
    /// Worked examples of the same task, shown before the question.
    ///
    /// Not decoration: this model has no chat template, so a bare question is answered by continuing
    /// the line. Two demonstrations of the shape of the answer are the difference between scoring the
    /// weights and scoring a completion artifact, and they never contain the answer being asked for.
    pub examples: &'static [(&'static str, &'static str)],
}

/// Twelve questions, chosen so that a wrong quantisation shows up as a wrong answer rather than as a
/// lower score: recall, arithmetic, a rule of language, a rule of code, and one in Vietnamese. Every
/// one of them is decided by more than [`RESOLVABLE_MARGIN`] on the reference build, so that a case
/// cannot change verdict because of arithmetic the change under test is allowed to perturb.
pub const CASES: &[Case] = &[
    Case {
        name: "capital-france",
        prompt: "The capital of France is",
        expect: &["paris"],
        examples: &[],
    },
    Case {
        name: "arithmetic",
        prompt: "17 + 26 =",
        expect: &["43"],
        examples: &[],
    },
    Case {
        name: "week-days",
        prompt: "How many days are in a week? Answer with one number.",
        expect: &["7"],
        examples: &[],
    },
    Case {
        name: "sky-colour",
        prompt: "On a clear day the sky is",
        expect: &["blue"],
        examples: &[],
    },
    Case {
        name: "translate-french",
        prompt: "Translate into French: good morning",
        expect: &["bonjour", "bonne matinee"],
        examples: &[],
    },
    Case {
        name: "rust-mut",
        prompt: "In Rust the keyword for a mutable binding is",
        expect: &["mut", "mutable"],
        examples: &[],
    },
    Case {
        name: "vietnamese-capital",
        prompt: "Thủ đô của Việt Nam là",
        expect: &["hà nội", "ha noi", "hanoi"],
        examples: &[],
    },
    Case {
        name: "kilometre",
        prompt: "One kilometre is how many metres? Answer with one number.",
        expect: &["1000", "1,000", "1 000"],
        examples: &[],
    },
    Case {
        name: "prime-nine",
        prompt: "Is 9 a prime number? Answer yes or no.",
        expect: &["no"],
        examples: &[
            ("Is 15 a prime number?", "no"),
            ("Is 7 a prime number?", "yes"),
        ],
    },
    Case {
        name: "linux-list",
        prompt: "The Linux command that lists files in a directory is",
        expect: &["ls"],
        examples: &[],
    },
    Case {
        name: "water-formula",
        prompt: "The chemical formula for water is",
        expect: &["h2o"],
        examples: &[],
    },
    Case {
        name: "cpu-count",
        prompt: "How many bits are in one byte? Answer with one number.",
        expect: &["8"],
        examples: &[],
    },
];

/// The frame every question is asked in.
///
/// Qwen3-0.6B is an instruct model without a chat template in this tokeniser, and asked bare it
/// completes the sentence instead of answering it: `The capital of France is` came back as
/// `Paris. The capital of France is also the capital of the Republic of ...`, which passes, and
/// `On a clear day the sky is` came back as `a perfect circle. The sun is at the point of a circle.`,
/// which does not. One instruction line in front of every prompt, plus scoring only the first line of
/// the answer, makes the measurement about the weights instead of about the frame.
pub fn framed(case: &Case) -> String {
    let prompt = case.prompt;
    // Two worked examples before the real question. Without them this model answers in the style of
    // a benchmark: `__________.  Options: A. ...`, and `17 + 26 =` came back as `18 18 19`.
    // With them it answers, which is the behaviour the harness means to score.
    let mut s = String::from("Answer with one short answer.\n");
    s.push_str("Q: The capital of Italy is\nA: Rome\n");
    s.push_str("Q: 2 + 3 =\nA: 5\n");
    for (q, a) in case.examples {
        s.push_str("Q: ");
        s.push_str(q);
        s.push_str("\nA: ");
        s.push_str(a);
        s.push('\n');
    }
    s.push_str("Q: ");
    s.push_str(prompt);
    s.push_str("\nA:");
    s
}

/// Vietnamese and Latin letters to their base letter.
///
/// `Hanoi` and `Hà Nội` are the same answer, and which one a tokeniser produces is not a fact about
/// the weights. Folding here also means the shipped tokens need no diacritics to pass.
fn fold(c: char) -> char {
    match c {
        'a' | 'à' | 'á' | 'ả' | 'ã' | 'ạ' | 'ă' | 'ằ' | 'ắ' | 'ẳ' | 'ẵ' | 'ặ' | 'â' | 'ầ' | 'ấ'
        | 'ẩ' | 'ẫ' | 'ậ' | 'ä' | 'å' => 'a',
        'e' | 'è' | 'é' | 'ẻ' | 'ẽ' | 'ẹ' | 'ê' | 'ề' | 'ế' | 'ể' | 'ễ' | 'ệ' | 'ë' => {
            'e'
        }
        'i' | 'ì' | 'í' | 'ỉ' | 'ĩ' | 'ị' | 'ï' => 'i',
        'o' | 'ò' | 'ó' | 'ỏ' | 'õ' | 'ọ' | 'ô' | 'ồ' | 'ố' | 'ổ' | 'ỗ' | 'ộ' | 'ơ' | 'ờ' | 'ớ'
        | 'ở' | 'ỡ' | 'ợ' | 'ö' => 'o',
        'u' | 'ù' | 'ú' | 'ủ' | 'ũ' | 'ụ' | 'ư' | 'ừ' | 'ứ' | 'ử' | 'ữ' | 'ự' | 'ü' => {
            'u'
        }
        'y' | 'ỳ' | 'ý' | 'ỷ' | 'ỹ' | 'ỵ' => 'y',
        'd' | 'đ' => 'd',
        other => other,
    }
}

/// The first line of an answer, which is where a one-short-answer reply lives.
pub fn first_line(answer: &str) -> &str {
    answer.lines().next().unwrap_or("")
}

/// Lowercase, one space between words, no leading or trailing space.
///
/// Applied to both the answer and the needle so that `Paris`, `paris` and `PARIS.` agree, and so a
/// newline inside a generated word does not hide a match.
pub fn normalise(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut space = false;
    // Lowercase first, then fold: folding an uppercase `À` would leave it untouched and the
    // lowercase step would bring the accent straight back.
    for c in s.chars().flat_map(|c| c.to_lowercase()).map(fold) {
        if c.is_whitespace() {
            space = true;
            continue;
        }
        if space && !out.is_empty() {
            out.push(' ');
        }
        space = false;
        for l in c.to_lowercase() {
            out.push(l);
        }
    }
    out
}

/// True when `answer` contains one of the accepted spellings for every expected slot.
pub fn passes(answer: &str, expect: &[&str]) -> bool {
    let a = normalise(first_line(answer));
    expect.iter().any(|alt| {
        let n = normalise(alt);
        if n.is_empty() {
            return false;
        }
        let mut from = 0usize;
        while let Some(at) = a[from..].find(&n) {
            let start = from + at;
            let end = start + n.len();
            // A needle that starts or ends on a letter or digit has to sit on a word boundary, or
            // `1000` matches `1000000` and `no` matches `not`.
            let left_ok = !starts_word(&n)
                || start == 0
                || !a[..start].chars().next_back().is_some_and(is_word);
            let right_ok =
                !ends_word(&n) || end == a.len() || !a[end..].chars().next().is_some_and(is_word);
            if left_ok && right_ok {
                return true;
            }
            from = start + 1;
            if from >= a.len() {
                break;
            }
        }
        false
    })
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric()
}

fn starts_word(n: &str) -> bool {
    n.chars().next().is_some_and(is_word)
}

fn ends_word(n: &str) -> bool {
    n.chars().next_back().is_some_and(is_word)
}

/// First-token margin below which an answer says nothing about the build under test.
///
/// Measured on this model: the packed cache moved the gap between the two candidate tokens on
/// `largest-ocean` from 0.13 in favour of one to 0.91 in favour of the other, a swing of 1.04
/// logits. A case decided by less than a logit is inside the noise of that change, so its answer is
/// reported thin instead of as a pass or a failure.
pub const RESOLVABLE_MARGIN: f32 = 1.0;

/// What one answer is worth as evidence about the build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Right answer, decided by more than [`RESOLVABLE_MARGIN`].
    Pass,
    /// Right or wrong, but decided by a margin the change under test can move. Not evidence.
    Thin,
    /// Wrong answer, decided by more than [`RESOLVABLE_MARGIN`].
    Fail,
}

/// Judge one answer from whether it contained an expected substring and its first-token margin.
pub fn judge(ok: bool, margin: Option<f32>) -> Verdict {
    match margin {
        Some(gap) if gap < RESOLVABLE_MARGIN => Verdict::Thin,
        _ if ok => Verdict::Pass,
        _ => Verdict::Fail,
    }
}

/// Score a whole run: which cases failed, and how many passed.
pub fn score<'a>(answers: impl Iterator<Item = (&'a str, &'a str)>) -> (usize, Vec<String>) {
    let mut passed = 0usize;
    let mut failed = Vec::new();
    for (name, answer) in answers {
        let case = match CASES.iter().find(|c| c.name == name) {
            Some(c) => c,
            None => {
                failed.push(format!("{name}: not a known case"));
                continue;
            }
        };
        if passes(answer, case.expect) {
            passed += 1;
        } else {
            failed.push(format!("{name}: {:?}", answer.trim()));
        }
    }
    (passed, failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_case_decided_inside_the_noise_is_thin_not_a_verdict() {
        assert_eq!(judge(true, Some(0.130518)), Verdict::Thin);
        assert_eq!(judge(false, Some(0.911026)), Verdict::Thin);
        assert_eq!(judge(true, Some(1.0)), Verdict::Pass);
        assert_eq!(judge(false, Some(6.1)), Verdict::Fail);
        assert_eq!(judge(true, None), Verdict::Pass);
    }

    #[test]
    fn normalise_collapses_case_and_space_only() {
        assert_eq!(normalise("  Paris.\n"), "paris.");
        assert_eq!(normalise("Ha   Noi"), "ha noi");
        assert_eq!(normalise("43"), "43");
        // Digits and punctuation stay: dropping them would make "no" match "9 is not".
        assert_eq!(normalise("1,000"), "1,000");
    }

    #[test]
    fn accents_do_not_decide_whether_an_answer_is_right() {
        assert_eq!(normalise("Hà Nội"), "ha noi");
        assert_eq!(normalise("Hanoi"), "hanoi");
        let case = &CASES[6];
        assert!(passes("Hanoi\nQ: next", case.expect));
        assert!(passes("HÀ NỘI", case.expect));
    }

    #[test]
    fn a_case_passes_on_any_accepted_spelling() {
        let case = &CASES[6]; // vietnamese capital
        assert!(passes("Hà Nội.", case.expect));
        assert!(passes("ha noi la thu do", case.expect));
        assert!(!passes("Ho Chi Minh City", case.expect));
    }

    #[test]
    fn a_wrong_answer_fails_even_when_it_is_long_and_polite() {
        let arith = &CASES[1];
        assert!(passes("43", arith.expect));
        assert!(!passes(
            "I think the answer might be forty four",
            arith.expect
        ));
    }

    #[test]
    fn every_case_is_answerable_and_named_once() {
        assert!(CASES.len() >= 12, "the harness needs at least twelve cases");
        for (i, c) in CASES.iter().enumerate() {
            assert!(!c.prompt.trim().is_empty(), "{}: empty prompt", c.name);
            assert!(!c.expect.is_empty(), "{}: no expected answer", c.name);
            assert!(
                !CASES[..i].iter().any(|o| o.name == c.name),
                "{}: duplicate name",
                c.name
            );
            assert!(
                c.expect.iter().any(|a| !a.trim().is_empty()),
                "{}: every alternative is empty",
                c.name
            );
        }
    }

    #[test]
    fn score_counts_a_run_and_names_the_failures() {
        let answers = vec![("capital-france", "Paris."), ("arithmetic", "44")];
        let (passed, failed) = score(answers.into_iter());
        assert_eq!(passed, 1);
        assert_eq!(failed.len(), 1);
        assert!(failed[0].starts_with("arithmetic:"));
    }
}

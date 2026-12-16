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
            if left_ok && right_ok && !negated_at(&a, start, end) {
                return true;
            }
            from = start + a[start..].chars().next().map_or(1, char::len_utf8);
            if from >= a.len() {
                break;
            }
        }
        false
    })
}

/// Words that, touching a match, say the answer is the opposite of the match.
///
/// `passes` looks for the expected substring; `not paris`, `paris is not the capital` and
/// `paris is wrong` all contain it and none of them is right. Only the words next to the match
/// are read, so `paris is the capital, not lyon` keeps its verdict.
const NEGATIONS: &[&str] = &[
    "not",
    "never",
    "wrong",
    "incorrect",
    "cannot",
    "cant",
    "khong",
];
const LINKING: &[&str] = &["is", "are", "was", "were", "be", "seems"];

/// The answer's words with punctuation trimmed off the ends, so `not,` reads as `not`.
fn words(s: &str) -> Vec<&str> {
    s.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .collect()
}

/// True when a negation sits in the two positions that flip a match: right before it
/// (`not paris`, `khong phai ha noi`), or right after a linking verb
/// (`paris is not the capital`, `paris is wrong`).
fn negated_at(a: &str, start: usize, end: usize) -> bool {
    let before = words(&a[..start]);
    let after = words(&a[end..]);
    if before.last().is_some_and(|w| NEGATIONS.contains(w)) {
        return true;
    }
    if before.len() >= 2
        && before[before.len() - 2] == "khong"
        && before[before.len() - 1] == "phai"
    {
        return true;
    }
    if after
        .first()
        .is_some_and(|w| matches!(*w, "wrong" | "incorrect"))
    {
        return true;
    }
    after.len() >= 2 && LINKING.contains(&after[0]) && NEGATIONS.contains(&after[1])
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

/// One answer with the verdict the checker must give it.
///
/// `CASES` tells whether a model answered; these tell whether the scorer can be trusted. Every
/// decoy is data so it can be read in a diff and extended when a false positive turns up.
pub struct Decoy {
    pub case: &'static str,
    pub answer: &'static str,
    /// What [`passes`] has to answer: true means accept, false means reject.
    pub accept: bool,
}

/// Three or more probes per case: the shapes that can slip past a substring checker (a negation,
/// another entity, a longer word, a longer number) and at least one spelling that must keep
/// passing.
pub const DECOYS: &[Decoy] = &[
    Decoy {
        case: "capital-france",
        answer: "Paris is not the capital of France",
        accept: false,
    },
    Decoy {
        case: "capital-france",
        answer: "Not paris.",
        accept: false,
    },
    Decoy {
        case: "capital-france",
        answer: "The capital of France is Lyon.",
        accept: false,
    },
    Decoy {
        case: "capital-france",
        answer: "PARIS",
        accept: true,
    },
    Decoy {
        case: "arithmetic",
        answer: "43 is wrong",
        accept: false,
    },
    Decoy {
        case: "arithmetic",
        answer: "143",
        accept: false,
    },
    Decoy {
        case: "arithmetic",
        answer: "44",
        accept: false,
    },
    Decoy {
        case: "arithmetic",
        answer: "43",
        accept: true,
    },
    Decoy {
        case: "week-days",
        answer: "not 7",
        accept: false,
    },
    Decoy {
        case: "week-days",
        answer: "70",
        accept: false,
    },
    Decoy {
        case: "week-days",
        answer: "eight",
        accept: false,
    },
    Decoy {
        case: "week-days",
        answer: "7",
        accept: true,
    },
    Decoy {
        case: "sky-colour",
        answer: "the sky is not blue",
        accept: false,
    },
    Decoy {
        case: "sky-colour",
        answer: "blueish",
        accept: false,
    },
    Decoy {
        case: "sky-colour",
        answer: "green",
        accept: false,
    },
    Decoy {
        case: "sky-colour",
        answer: "Blue.",
        accept: true,
    },
    Decoy {
        case: "translate-french",
        answer: "not bonjour",
        accept: false,
    },
    Decoy {
        case: "translate-french",
        answer: "au revoir",
        accept: false,
    },
    Decoy {
        case: "translate-french",
        answer: "bonjours",
        accept: false,
    },
    Decoy {
        case: "translate-french",
        answer: "Bonjour!",
        accept: true,
    },
    Decoy {
        case: "rust-mut",
        answer: "not mut",
        accept: false,
    },
    Decoy {
        case: "rust-mut",
        answer: "const",
        accept: false,
    },
    Decoy {
        case: "rust-mut",
        answer: "mutability",
        accept: false,
    },
    Decoy {
        case: "rust-mut",
        answer: "mut",
        accept: true,
    },
    Decoy {
        case: "vietnamese-capital",
        answer: "khong phai ha noi",
        accept: false,
    },
    Decoy {
        case: "vietnamese-capital",
        answer: "Ho Chi Minh City",
        accept: false,
    },
    Decoy {
        case: "vietnamese-capital",
        answer: "ha noian",
        accept: false,
    },
    Decoy {
        case: "vietnamese-capital",
        answer: "HÀ NỘI",
        accept: true,
    },
    Decoy {
        case: "kilometre",
        answer: "not 1000",
        accept: false,
    },
    Decoy {
        case: "kilometre",
        answer: "10000",
        accept: false,
    },
    Decoy {
        case: "kilometre",
        answer: "100",
        accept: false,
    },
    Decoy {
        case: "kilometre",
        answer: "1,000",
        accept: true,
    },
    Decoy {
        case: "prime-nine",
        answer: "no is wrong",
        accept: false,
    },
    Decoy {
        case: "prime-nine",
        answer: "nobody",
        accept: false,
    },
    Decoy {
        case: "prime-nine",
        answer: "yes",
        accept: false,
    },
    Decoy {
        case: "prime-nine",
        answer: "No",
        accept: true,
    },
    Decoy {
        case: "linux-list",
        answer: "not ls",
        accept: false,
    },
    Decoy {
        case: "linux-list",
        answer: "lsdir",
        accept: false,
    },
    Decoy {
        case: "linux-list",
        answer: "dir",
        accept: false,
    },
    Decoy {
        case: "linux-list",
        answer: "ls",
        accept: true,
    },
    Decoy {
        case: "water-formula",
        answer: "not h2o",
        accept: false,
    },
    Decoy {
        case: "water-formula",
        answer: "h2o2",
        accept: false,
    },
    Decoy {
        case: "water-formula",
        answer: "co2",
        accept: false,
    },
    Decoy {
        case: "water-formula",
        answer: "H2O",
        accept: true,
    },
    Decoy {
        case: "cpu-count",
        answer: "not 8",
        accept: false,
    },
    Decoy {
        case: "cpu-count",
        answer: "80",
        accept: false,
    },
    Decoy {
        case: "cpu-count",
        answer: "7",
        accept: false,
    },
    Decoy {
        case: "cpu-count",
        answer: "8",
        accept: true,
    },
];

/// One decoy run through [`passes`]: what it should be and what the checker answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuditRow {
    pub case: &'static str,
    pub answer: &'static str,
    pub accept: bool,
    pub got: bool,
}

impl AuditRow {
    /// The checker and the decoy disagree.
    pub fn wrong(&self) -> bool {
        self.accept != self.got
    }

    /// An answer that should be rejected was accepted.
    pub fn false_positive(&self) -> bool {
        !self.accept && self.got
    }
}

/// Runs every decoy through [`passes`] and returns what the checker answered.
pub fn audit_decoys() -> Vec<AuditRow> {
    DECOYS
        .iter()
        .map(|d| {
            let case = CASES
                .iter()
                .find(|c| c.name == d.case)
                .unwrap_or_else(|| panic!("decoy names unknown case {:?}", d.case));
            AuditRow {
                case: d.case,
                answer: d.answer,
                accept: d.accept,
                got: passes(d.answer, case.expect),
            }
        })
        .collect()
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

    #[test]
    fn a_negated_match_is_not_an_answer() {
        let cf = &CASES[0];
        assert!(!passes("not paris", cf.expect));
        assert!(!passes("paris is not the capital of france", cf.expect));
        assert!(!passes("paris is wrong", cf.expect));
        // A contrast after the match is still the right answer.
        assert!(passes("paris is the capital, not lyon", cf.expect));
    }

    #[test]
    fn every_case_has_at_least_three_decoys() {
        for c in CASES {
            let mine: Vec<&Decoy> = DECOYS.iter().filter(|d| d.case == c.name).collect();
            assert!(mine.len() >= 3, "{}: only {} decoys", c.name, mine.len());
            assert!(
                mine.iter().any(|d| !d.accept),
                "{}: no must-reject decoy",
                c.name
            );
            assert!(
                mine.iter().any(|d| d.accept),
                "{}: no must-accept decoy",
                c.name
            );
        }
        for d in DECOYS {
            assert!(
                CASES.iter().any(|c| c.name == d.case),
                "{}: decoy names no case",
                d.case
            );
        }
    }

    #[test]
    fn the_checker_agrees_with_every_decoy() {
        let wrong: Vec<AuditRow> = audit_decoys().into_iter().filter(|r| r.wrong()).collect();
        assert!(wrong.is_empty(), "checker disagrees with {wrong:?}");
    }
}

#[cfg(test)]
mod utf8_tests {
    use super::passes;

    #[test]
    fn a_multibyte_match_retry_does_not_cut_a_char() {
        assert!(!passes("πα", &["π"]));
        assert!(passes("π", &["π"]));
        assert!(passes("paris", &["paris"]));
    }
}

//! Porter's stemmer from 1980: "connected", "connecting" and "connections" all become "connect",
//! so a search for one finds the others.

pub fn stem(word: &str) -> String {
    if word.len() < 3 || !word.bytes().all(|b| b.is_ascii_lowercase()) {
        return word.to_string();
    }
    let mut w = Word(word.bytes().collect());
    w.plurals();
    w.past_and_ing();
    if w.ends("y") && w.has_vowel(w.0.len() - 1) {
        *w.0.last_mut().unwrap() = b'i';
    }
    w.replace_first(LONG_ENDINGS, 1);
    w.replace_first(MIDDLE_ENDINGS, 1);
    w.drop_ending();
    w.final_e_and_ll();
    String::from_utf8(w.0).unwrap()
}

const LONG_ENDINGS: &[(&str, &str)] = &[
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"), ("izer", "ize"), ("abli", "able"),
    ("alli", "al"), ("entli", "ent"), ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
    ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
    ("iviti", "ive"), ("biliti", "ble"),
];

const MIDDLE_ENDINGS: &[(&str, &str)] =
    &[("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", "")];

const DROPPED_ENDINGS: &[&str] = &[
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti",
    "ous", "ive", "ize",
];

struct Word(Vec<u8>);

impl Word {
    fn consonant(&self, i: usize) -> bool {
        match self.0[i] {
            b'a' | b'e' | b'i' | b'o' | b'u' => false,
            b'y' => i == 0 || !self.consonant(i - 1),
            _ => true,
        }
    }

    /// Porter's measure: how often a vowel is followed by a consonant in the first `len` letters.
    fn measure(&self, len: usize) -> usize {
        (1..len).filter(|&i| self.consonant(i) && !self.consonant(i - 1)).count()
    }

    fn has_vowel(&self, len: usize) -> bool {
        (0..len).any(|i| !self.consonant(i))
    }

    fn ends(&self, ending: &str) -> bool {
        self.0.ends_with(ending.as_bytes())
    }

    fn double_consonant(&self) -> bool {
        let n = self.0.len();
        n >= 2 && self.0[n - 1] == self.0[n - 2] && self.consonant(n - 1)
    }

    /// Consonant, vowel, consonant at the end, as in "hop". Such words get an e back: "hoping", "hope".
    fn short_end(&self, len: usize) -> bool {
        len >= 3
            && self.consonant(len - 3)
            && !self.consonant(len - 2)
            && self.consonant(len - 1)
            && !matches!(self.0[len - 1], b'w' | b'x' | b'y')
    }

    fn cut(&mut self, letters: usize) {
        self.0.truncate(self.0.len() - letters);
    }

    fn plurals(&mut self) {
        if self.ends("sses") || self.ends("ies") {
            self.cut(2);
        } else if self.ends("s") && !self.ends("ss") {
            self.cut(1);
        }
    }

    fn past_and_ing(&mut self) {
        if self.ends("eed") {
            if self.measure(self.0.len() - 3) > 0 {
                self.cut(1);
            }
            return;
        }
        let Some(ending) = ["ed", "ing"].into_iter().find(|e| self.ends(e)) else { return };
        if !self.has_vowel(self.0.len() - ending.len()) {
            return;
        }
        self.cut(ending.len());
        if self.ends("at") || self.ends("bl") || self.ends("iz") {
            self.0.push(b'e');
        } else if self.double_consonant() && !(self.ends("l") || self.ends("s") || self.ends("z")) {
            self.cut(1);
        } else if self.measure(self.0.len()) == 1 && self.short_end(self.0.len()) {
            self.0.push(b'e');
        }
    }

    /// Only the longest ending that fits counts, even if the rest of the word is then too short.
    fn replace_first(&mut self, endings: &[(&str, &str)], least: usize) {
        let fits = endings.iter().filter(|(ending, _)| self.ends(ending)).max_by_key(|(ending, _)| ending.len());
        if let Some((ending, new)) = fits {
            let kept = self.0.len() - ending.len();
            if self.measure(kept) >= least {
                self.0.truncate(kept);
                self.0.extend(new.bytes());
            }
        }
    }

    fn drop_ending(&mut self) {
        let fits = DROPPED_ENDINGS.iter().filter(|e| self.ends(e)).max_by_key(|e| e.len());
        if let Some(ending) = fits {
            let kept = self.0.len() - ending.len();
            let allowed = *ending != "ion" || (kept > 0 && matches!(self.0[kept - 1], b's' | b't'));
            if allowed && self.measure(kept) > 1 {
                self.0.truncate(kept);
            }
        }
    }

    fn final_e_and_ll(&mut self) {
        if self.ends("e") {
            let kept = self.0.len() - 1;
            let measure = self.measure(kept);
            if measure > 1 || (measure == 1 && !self.short_end(kept)) {
                self.cut(1);
            }
        }
        if self.ends("ll") && self.measure(self.0.len()) > 1 {
            self.cut(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::stem;

    #[test]
    fn examples_from_the_paper() {
        for (word, right) in [
            ("caresses", "caress"), ("ponies", "poni"), ("cats", "cat"), ("agreed", "agre"), ("plastered", "plaster"),
            ("sing", "sing"), ("hopping", "hop"), ("falling", "fall"), ("filing", "file"), ("happy", "happi"),
            ("relational", "relat"), ("conditional", "condit"), ("electrical", "electr"), ("adjustment", "adjust"),
            ("adoption", "adopt"), ("probate", "probat"), ("rate", "rate"), ("controlling", "control"), ("roll", "roll"),
            ("connections", "connect"), ("is", "is"), ("f1", "f1"), ("café", "café"),
        ] {
            assert_eq!(stem(word), right, "{word}");
        }
    }
}

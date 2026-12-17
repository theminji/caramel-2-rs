//! English speech normalization for a text chunk between pause tokens.
use std::borrow::Cow;

const SMALL: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

fn word(out: &mut String, s: &str) {
    if out.ends_with(char::is_alphanumeric) {
        out.push(' ');
    }
    out.push_str(s);
}

fn cardinal(out: &mut String, n: u64) {
    if n < 20 {
        return word(out, SMALL[n as usize]);
    }
    for (scale, name) in [
        (1_000_000_000_000_000_000, "quintillion"),
        (1_000_000_000_000_000, "quadrillion"),
        (1_000_000_000_000, "trillion"),
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1000, "thousand"),
        (100, "hundred"),
    ] {
        if n >= scale {
            cardinal(out, n / scale);
            word(out, name);
            if !n.is_multiple_of(scale) {
                cardinal(out, n % scale);
            }
            return;
        }
    }
    word(out, TENS[(n / 10) as usize]);
    if !n.is_multiple_of(10) {
        word(out, SMALL[(n % 10) as usize]);
    }
}

fn day(out: &mut String, n: usize) {
    const ORDINAL: [&str; 21] = [
        "",
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "sixth",
        "seventh",
        "eighth",
        "ninth",
        "tenth",
        "eleventh",
        "twelfth",
        "thirteenth",
        "fourteenth",
        "fifteenth",
        "sixteenth",
        "seventeenth",
        "eighteenth",
        "nineteenth",
        "twentieth",
    ];
    match n {
        1..=20 => word(out, ORDINAL[n]),
        30 => word(out, "thirtieth"),
        _ => {
            word(out, TENS[n / 10]);
            word(out, ORDINAL[n % 10]);
        }
    }
}

fn digits(s: &str) -> usize {
    s.bytes().take_while(u8::is_ascii_digit).count()
}

fn date(out: &mut String, s: &str, first: usize) -> Option<usize> {
    let sep = *s.as_bytes().get(first)?;
    match (first, sep) {
        (4, b'-') | (1..=2, b'/') => (),
        _ => return None,
    }
    let mid = first + 1;
    let second = digits(&s[mid..]);
    if !(1..=2).contains(&second) || *s.as_bytes().get(mid + second)? != sep {
        return None;
    }
    let last = mid + second + 1;
    let end = last + digits(&s[last..]);
    let (y, m, d) = if sep == b'-' {
        (&s[..first], &s[mid..last - 1], &s[last..end])
    } else {
        (&s[last..end], &s[..first], &s[mid..last - 1])
    };
    if y.len() != 4 || !(1..=2).contains(&d.len()) {
        return None;
    }
    let year = y.parse::<u64>().ok()?;
    let month = m.parse::<usize>().ok()?;
    let day_num = d.parse::<usize>().ok()?;
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let max = match month {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    if year == 0 || !(1..=12).contains(&month) || !(1..=max).contains(&day_num) {
        out.push_str(&s[..end]);
    } else {
        word(out, MONTHS[month - 1]);
        day(out, day_num);
        if (1100..=1999).contains(&year) || (2010..=2099).contains(&year) {
            cardinal(out, year / 100);
            if year % 100 == 0 {
                word(out, "hundred");
            } else {
                if year % 100 < 10 {
                    word(out, "oh");
                }
                cardinal(out, year % 100);
            }
        } else {
            cardinal(out, year);
        }
    }
    Some(end)
}

fn spell_digits(out: &mut String, s: &str) {
    for b in s.bytes().filter(u8::is_ascii_digit) {
        word(out, SMALL[(b - b'0') as usize]);
    }
}

fn number(out: &mut String, s: &str, currency: Option<(&str, &str)>) -> usize {
    let mut end = digits(s);
    if currency.is_none()
        && let Some(len) = date(out, s, end)
    {
        return len;
    }
    let mut value = s[..end].parse::<u64>().ok();
    if end <= 3 {
        while s[end..].starts_with(',') && digits(&s[end + 1..]) == 3 {
            let group = s[end + 1..end + 4].parse::<u64>().unwrap();
            value = value.and_then(|v| v.checked_mul(1000)?.checked_add(group));
            end += 4;
        }
    }
    let integer = &s[..end];
    if let Some(n @ 1..=31) = value
        && currency.is_none()
    {
        let suffix = match n {
            1 | 21 | 31 => "st",
            2 | 22 => "nd",
            3 | 23 => "rd",
            _ => "th",
        };
        if s[end..]
            .strip_prefix(suffix)
            .is_some_and(|tail| !tail.starts_with(char::is_alphanumeric))
        {
            day(out, n as usize);
            return end + 2;
        }
    }
    if let Some(n) = value
        && (currency.is_some() || !integer.starts_with('0') || integer.len() == 1)
    {
        cardinal(out, n);
    } else {
        spell_digits(out, integer);
    }
    let mut fraction = "";
    if let Some(tail) = s[end..].strip_prefix('.') {
        fraction = &tail[..digits(tail)];
        if !fraction.is_empty() {
            end += 1 + fraction.len();
        }
    }
    if let Some((unit, cent)) = currency
        && fraction.len() <= 2
    {
        word(out, unit);
        if value != Some(1) {
            out.push('s');
        }
        if let Ok(mut cents) = fraction.parse::<u64>() {
            if fraction.len() == 1 {
                cents *= 10;
            }
            if cents > 0 {
                word(out, "and");
                cardinal(out, cents);
                if cent == "penny" && cents != 1 {
                    word(out, "pence");
                } else {
                    word(out, cent);
                    if cents != 1 {
                        out.push('s');
                    }
                }
            }
        }
    } else {
        if !fraction.is_empty() {
            word(out, "point");
            spell_digits(out, fraction);
        }
        if let Some((unit, _)) = currency {
            word(out, unit);
            out.push('s');
        }
    }
    end
}

pub fn normalize(s: &str) -> Cow<'_, str> {
    let mut out = String::new();
    let mut rest = s;
    let mut unchanged = 0;
    while let Some(c) = rest.chars().next() {
        let mut after = &rest[c.len_utf8()..];
        let next_digit = after.as_bytes().first().is_some_and(u8::is_ascii_digit);
        let spoken = match c {
            '0'..='9' => None,
            '$' | '€' | '£' if next_digit => None,
            '$' => Some("dollars"),
            '€' => Some("euros"),
            '£' => Some("pounds"),
            '&' => Some("and"),
            '@' => Some("at"),
            '#' => Some("number"),
            '%' => Some("percent"),
            '+' => Some("plus"),
            '=' => Some("equals"),
            '*' | '×' => Some("times"),
            '÷' => Some("divided by"),
            '/' => Some("slash"),
            '°' if after.starts_with(['C', 'F'])
                && !after[1..].starts_with(char::is_alphabetic) =>
            {
                let unit = if after.starts_with('C') {
                    "degrees Celsius"
                } else {
                    "degrees Fahrenheit"
                };
                after = &after[1..];
                Some(unit)
            }
            '°' => Some("degrees"),
            '<' => Some("less than"),
            '>' => Some("greater than"),
            '−' => Some("minus"),
            '-' if next_digit || after.starts_with(['$', '£', '€']) => Some("minus"),
            _ => {
                rest = after;
                continue;
            }
        };
        if out.is_empty() {
            out.reserve(s.len() + 64);
        }
        out.push_str(&s[unchanged..s.len() - rest.len()]);
        if let Some(label) = spoken {
            word(&mut out, label);
            rest = after;
        } else {
            let currency = match c {
                '$' => Some(("dollar", "cent")),
                '€' => Some(("euro", "cent")),
                '£' => Some(("pound", "penny")),
                _ => None,
            };
            if currency.is_some() {
                rest = after;
            }
            rest = &rest[number(&mut out, rest, currency)..];
        }
        if rest.starts_with(char::is_alphabetic) {
            out.push(' ');
        }
        unchanged = s.len() - rest.len();
    }
    if unchanged == 0 {
        return Cow::Borrowed(s);
    }
    out.push_str(&s[unchanged..]);
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_is_borrowed() {
        assert!(matches!(
            normalize("Well… I'm here, café and all-day service!"),
            Cow::Borrowed(_)
        ));
    }
    #[test]
    fn calendar_dates() {
        for (input, expected) in [
            ("2026-12-17", "December seventeenth twenty twenty six"),
            ("2/29/2000!", "February twenty ninth two thousand!"),
            ("12/31/1999", "December thirty first nineteen ninety nine"),
            ("2025-02-29, 2/29/1900", "2025-02-29, 2/29/1900"),
            ("April 1st & May 23rd", "April first and May twenty third"),
        ] {
            assert_eq!(normalize(input), expected);
        }
    }
    #[test]
    fn quantities_and_symbols() {
        for (input, expected) in [
            (
                "$1,234.50",
                "one thousand two hundred thirty four dollars and fifty cents",
            ),
            (
                "€1.01 & £2.05",
                "one euro and one cent and two pounds and five pence",
            ),
            (
                "-3.05% @ 20°C",
                "minus three point zero five percent at twenty degrees Celsius",
            ),
            (
                "#007: 2+3=5.",
                "number zero zero seven: two plus three equals five.",
            ),
            ("3×4 > 10", "three times four greater than ten"),
            ("Hi 👋 0.50!", "Hi 👋 zero point five zero!"),
            ("1,000,002", "one million two"),
        ] {
            assert_eq!(normalize(input), expected);
        }
        assert_eq!(normalize(&"9".repeat(32)), vec!["nine"; 32].join(" "));
    }
}

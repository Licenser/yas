use super::Sizes;
use crate::kernels::RESIZED;
use std::ptr;

/// Each build that a run times has modules, and takes the place of one of yas's own once.
#[test]
fn a_build_has_one_module_in_the_place_of_each_that_it_changes() {
    let numbers = Sizes::ALL.map(|Sizes(number)| number);
    for number in numbers {
        assert!(
            RESIZED.iter().any(|of| of.sizes == number),
            "build {number}"
        );
    }
    for (at, of) in RESIZED.iter().enumerate() {
        assert!(numbers.contains(&of.sizes), "build {}", of.sizes);
        let again =
            |other: &&crate::kernels::Resized| other.sizes == of.sizes && ptr::eq(other.of, of.of);
        assert!(
            !RESIZED[at + 1..].iter().any(|other| again(&other)),
            "build {} has a module twice",
            of.sizes
        );
    }
}

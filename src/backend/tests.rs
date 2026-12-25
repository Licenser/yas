use super::AttendHeld;

/// A pass runs with its queries in registers past the whole blocks a multiprocessor that its backend
/// states for the precision of the rows and for one key head or more.
#[test]
fn queries_go_to_registers_past_the_stated_blocks() {
    let held = AttendHeld {
        kernels: [(), ()],
        shared: 0,
        past: [[4, 1], [5, 2]],
    };
    for (key_heads, halves, bytes) in [(1, 40, 50), (2, 10, 20), (4, 10, 20)] {
        assert_eq!(held.outrun(halves, key_heads, 10), [false, false]);
        assert_eq!(held.outrun(halves + 1, key_heads, 10), [true, false]);
        assert_eq!(held.outrun(bytes, key_heads, 10), [true, false]);
        assert_eq!(held.outrun(bytes + 1, key_heads, 10), [true, true]);
    }
}

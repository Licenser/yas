//! A template that writes calls, for the tests of those who read them.

/// Writes the calls of the message `m` as DeepSeek-V4.1's chat template does.
pub const CALLS: &str = "\
{% for c in m.tool_calls or [] %}{{ '<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"' + c.function.name }}\
{% for name, value in c.function.arguments|items %}\
{{ '\">\n<｜DSML｜ parameter name=\"' + name + '\" string=\"true\">' + value }}\
{{ '</｜DSML｜ parameter>' }}{% endfor %}{{ '\n</｜DSML｜ invoke>\n</｜DSML｜ calls>' }}\
{% endfor %}";

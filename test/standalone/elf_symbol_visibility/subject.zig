const std = @import("std");

fn hiddenFn(x: u32) callconv(.c) u32 {
    return x + 1;
}

fn protectedFn(x: u32) callconv(.c) u32 {
    return x + 2;
}

fn defaultFn(x: u32) callconv(.c) u32 {
    return x + 3;
}

comptime {
    @export(&hiddenFn, .{
        .name = "zest_test_hidden_sym",
        .linkage = .weak,
        .visibility = .hidden,
    });
    @export(&protectedFn, .{
        .name = "zest_test_protected_sym",
        .linkage = .strong,
        .visibility = .protected,
    });
    @export(&defaultFn, .{
        .name = "zest_test_default_sym",
        .linkage = .strong,
        .visibility = .default,
    });
}

extern fn zest_test_hidden_sym(u32) u32;
extern fn zest_test_protected_sym(u32) u32;
extern fn zest_test_default_sym(u32) u32;

pub fn main() void {
    // Reference all three exported symbols so --gc-sections retains them,
    // and exercise memory operations so compiler_rt symbols are linked.
    var a: [64]u8 = @splat(1);
    var b: [64]u8 = @splat(2);
    @memcpy(&a, &b);
    std.mem.doNotOptimizeAway(&a);
    const sum = zest_test_hidden_sym(10) + zest_test_protected_sym(20) + zest_test_default_sym(30);
    std.mem.doNotOptimizeAway(sum);
}

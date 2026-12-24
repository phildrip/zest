pub const Fn0 = *const fn () callconv(.c) u64;
pub const Fn2 = *const fn (u64, u64) callconv(.c) u64;
pub const Fn6 = *const fn (u64, u64, u64, u64, u64, u64) callconv(.c) u64;

pub const CallArgs = extern struct {
    fp: Fn6,
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
};

// Compiled by ZestSSA (all outer params in GPRs).
export fn zessa_call_0(fp: Fn0) callconv(.c) u64 {
    return fp();
}

export fn zessa_call_2(fp: Fn2, a: u64, b: u64) callconv(.c) u64 {
    return fp(a, b);
}

export fn zessa_call_6_struct(args: *const CallArgs) callconv(.c) u64 {
    return args.fp(args.a, args.b, args.c, args.d, args.e, args.f);
}

// Falls back to x86_64/CodeGen.zig (7th SysV argument on stack).
export fn codegen_call_6(fp: Fn6, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) callconv(.c) u64 {
    return fp(a, b, c, d, e, f);
}

export fn dense_switch(x: u32) callconv(.c) u64 {
    return switch (x) {
        0 => 101,
        1 => 202,
        2 => 303,
        3 => 404,
        4 => 505,
        5 => 606,
        6 => 707,
        7 => 808,
        8 => 909,
        9 => 1010,
        10 => 1111,
        11 => 1212,
        12 => 1313,
        13 => 1414,
        14 => 1515,
        15 => 1616,
        else => 9999,
    };
}

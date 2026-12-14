//! Small, model-independent CAPTCHA detection and inference facade.
//! Model evaluation is intended for authorized testing and owned fixtures.
pub const detector = @import("detector.zig");
pub const inference = @import("inference.zig");

test {
    _ = detector;
    _ = inference;
}

//! Backend-neutral facade for pretrained classifiers on caller-owned tensors.
//! No hidden allocations or model downloads: the host provides inference.
const std = @import("std");

pub const Image = struct {
    pixels: []const u8,
    width: usize,
    height: usize,
    channels: usize = 3,

    pub fn validate(self: Image, max_pixels: usize) !void {
        if (self.width == 0 or self.height == 0 or self.channels == 0) return error.InvalidDimensions;
        if (self.channels != 1 and self.channels != 3 and self.channels != 4) return error.UnsupportedChannels;
        const count = std.math.mul(usize, self.width, self.height) catch return error.ImageTooLarge;
        if (count > max_pixels) return error.ImageTooLarge;
        const bytes = std.math.mul(usize, count, self.channels) catch return error.ImageTooLarge;
        if (self.pixels.len != bytes) return error.InvalidImageSize;
    }
};

pub const Prediction = struct {
    label: []const u8,
    confidence: f32,

    pub fn validate(self: Prediction) !void {
        if (!std.math.isFinite(self.confidence) or self.confidence < 0 or self.confidence > 1)
            return error.InvalidConfidence;
        if (self.label.len == 0) return error.EmptyLabel;
    }
};

/// Caller maintains context lifetime through the call. Labels remain owned by
/// the backend, so copy them if the result must outlive the backend.
pub const Backend = struct {
    context: *anyopaque,
    predict: *const fn (context: *anyopaque, image: Image) anyerror!Prediction,
};

pub fn run(backend: Backend, image: Image, max_pixels: usize) !Prediction {
    try image.validate(max_pixels);
    const prediction = try backend.predict(backend.context, image);
    try prediction.validate();
    return prediction;
}

test "rejects malformed images before invoking backend" {
    const Harness = struct {
        var called: bool = false;
        fn predict(_: *anyopaque, _: Image) anyerror!Prediction {
            called = true;
            return .{ .label = "fixture", .confidence = 0.9 };
        }
    };
    var ctx: u8 = 0;
    const backend: Backend = .{ .context = &ctx, .predict = Harness.predict };
    try std.testing.expectError(error.InvalidImageSize, run(backend, .{
        .pixels = &.{ 1, 2 }, .width = 1, .height = 1, .channels = 3,
    }, 1_000));
    try std.testing.expect(!Harness.called);
}

test "valid input reaches pretrained backend adapter" {
    const Harness = struct {
        fn predict(_: *anyopaque, _: Image) anyerror!Prediction {
            return .{ .label = "test-fixture", .confidence = 0.95 };
        }
    };
    var ctx: u8 = 0;
    const backend: Backend = .{ .context = &ctx, .predict = Harness.predict };
    const result = try run(backend, .{
        .pixels = &.{ 4, 5, 6 }, .width = 1, .height = 1, .channels = 3,
    }, 1_000);
    try std.testing.expectEqualStrings("test-fixture", result.label);
}

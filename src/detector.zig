//! Detection from explicitly supplied browser/DOM signals.
const std = @import("std");

pub const Signals = struct {
    /// Whether the page contains a visible user challenge widget.
    visible_challenge: bool = false,
    /// Whether a trusted caller identified a CAPTCHA widget.
    known_widget: bool = false,
    /// Whether an access-control challenge was explicitly reported by the app.
    challenge_response: bool = false,
};

pub const Detection = enum {
    none,
    suspected,
    present,
};

pub fn detect(signals: Signals) Detection {
    if (signals.known_widget or signals.challenge_response) return .present;
    if (signals.visible_challenge) return .suspected;
    return .none;
}

test "empty signals do not invent a CAPTCHA" {
    try std.testing.expectEqual(Detection.none, detect(.{}));
}

test "explicit challenge takes precedence" {
    try std.testing.expectEqual(Detection.present, detect(.{ .known_widget = true }));
    try std.testing.expectEqual(Detection.present, detect(.{ .challenge_response = true }));
    try std.testing.expectEqual(Detection.suspected, detect(.{ .visible_challenge = true }));
}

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

pub const Reason = enum {
    none,
    visible_widget,
    confirmed_widget,
    explicit_challenge,
};

pub const Assessment = struct {
    detection: Detection,
    reason: Reason,

    pub fn requiresReview(self: Assessment) bool {
        return self.detection != .none;
    }
};

/// Conservative assessment for embedding applications. A suspected challenge
/// requires review; absence of signals does not prove access was granted.
pub fn assess(signals: Signals) Assessment {
    if (signals.challenge_response) return .{ .detection = .present, .reason = .explicit_challenge };
    if (signals.known_widget) return .{ .detection = .present, .reason = .confirmed_widget };
    if (signals.visible_challenge) return .{ .detection = .suspected, .reason = .visible_widget };
    return .{ .detection = .none, .reason = .none };
}

test "assessment agrees with detection for every signal combination" {
    for (0..8) |bits| {
        const signals: Signals = .{
            .visible_challenge = (bits & 1) != 0,
            .known_widget = (bits & 2) != 0,
            .challenge_response = (bits & 4) != 0,
        };
        const result = assess(signals);
        try std.testing.expectEqual(detect(signals), result.detection);
        try std.testing.expectEqual(bits != 0, result.requiresReview());
    }
}

test "assessment reports strongest evidence" {
    try std.testing.expectEqual(Reason.explicit_challenge, assess(.{
        .visible_challenge = true,
        .known_widget = true,
        .challenge_response = true,
    }).reason);
    try std.testing.expectEqual(Reason.confirmed_widget, assess(.{ .known_widget = true }).reason);
    try std.testing.expectEqual(Reason.visible_widget, assess(.{ .visible_challenge = true }).reason);
    try std.testing.expectEqual(Reason.none, assess(.{}).reason);
}

const std = @import("std");

pub const lfs_prefix = "version https://git-lfs.github.com/spec/v1";

/// Validate the payload envelope before handing bytes to a model parser.
/// This does not establish ONNX graph compatibility.
pub fn validate(bytes: []const u8, max_bytes: usize) !void {
    if (bytes.len == 0) return error.EmptyModel;
    if (std.mem.startsWith(u8, bytes, lfs_prefix)) return error.UnresolvedLfsPointer;
    if (bytes.len > max_bytes) return error.ModelTooLarge;
}

pub fn checksum(bytes: []const u8) [32]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return digest;
}

test "reject empty and oversized payloads" {
    try std.testing.expectError(error.EmptyModel, validate("", 100));
    try std.testing.expectError(error.ModelTooLarge, validate("abc", 2));
}

test "reject unresolved LFS pointer" {
    try std.testing.expectError(error.UnresolvedLfsPointer, validate(lfs_prefix ++ "\n", 1024));
}

test "checksum is deterministic" {
    try std.testing.expectEqual(checksum("abc"), checksum("abc"));
    try std.testing.expect(!std.mem.eql(u8, &checksum("abc"), &checksum("abd")));
}

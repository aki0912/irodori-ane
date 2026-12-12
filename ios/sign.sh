#!/bin/sh
set -eu
: "${PROFILE:?set PROFILE to an iOS development provisioning profile}"
: "${IDENTITY:?set IDENTITY to an Apple Development signing identity}"
app=build-ios/IrodoriBench.app
team=$(security cms -D -i "$PROFILE" | plutil -extract TeamIdentifier.0 raw -)
bundle=$(plutil -extract CFBundleIdentifier raw "$app/Info.plist")
cp "$PROFILE" "$app/embedded.mobileprovision"
cat > build-ios/entitlements.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
    <key>application-identifier</key><string>$team.$bundle</string>
    <key>com.apple.developer.team-identifier</key><string>$team</string>
    <key>get-task-allow</key><true/>
</dict>
</plist>
PLIST
codesign --force --sign "$IDENTITY" --entitlements build-ios/entitlements.plist "$app"
codesign --verify --strict "$app"

# VisionGuide iOS app (ARKit + LiDAR) — build on a Mac

The app streams camera + LiDAR depth + confidence + gravity/pose to the same server as the Safari demo
(`/ws`, `server/schemas.py`) and speaks the Korean guidance (AVSpeechSynthesizer, works in silent mode,
haptic on critical events). See [docs/RUNNING.md](../../docs/RUNNING.md) for starting the server.

## One-time setup (Mac M1)
1. Install **Xcode** from the App Store (~10 GB), open it once, accept the licence.
2. Xcode → Settings → Accounts → `+` → Apple ID (a free Apple ID is enough).
3. Terminal: install Homebrew if missing (https://brew.sh), then `brew install xcodegen`.

## Build and install
```bash
cd ~/Downloads/VisionGuide        # the unzipped folder
xcodegen generate
open VisionGuide.xcodeproj
```
In Xcode:
1. Select target **VisionGuide** → *Signing & Capabilities* → Team = your Apple ID (Personal Team).
   If it says the bundle id is unavailable, change `kr.ac.visionguide.demo` to something unique,
   e.g. `kr.ac.visionguide.<yourname>`.
2. Connect the iPhone with a USB-C cable → on the iPhone tap **Trust**.
3. iPhone: Settings → Privacy & Security → **Developer Mode** → On (restarts the phone).
4. Choose the iPhone as run destination (top bar) → press **▶ Run**.
5. First launch only: iPhone Settings → General → VPN & Device Management → your Apple ID → **Trust**.

A free Apple ID signs the app for 7 days; after that just press ▶ Run again from the Mac.

## Demo
1. Start the server (docs/RUNNING.md) on a machine the iPhone can reach on the same network.
2. iPhone app: enter the server address, e.g. `wss://<server-ip>:<port>/ws`, then **시작**.
3. Allow camera + local network when asked. The top line shows `깊이 LiDAR` when depth is used.

## Without XcodeGen
Xcode → File → New → Project → iOS App (SwiftUI, name VisionGuide) → delete its two default .swift files →
drag the files from `Sources/` into the project → target *Info* tab: add *Privacy - Camera Usage Description*
and *Privacy - Local Network Usage Description* → Run.

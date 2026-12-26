# Camera sources and language selection

The same application accepts a camera device, a video file, or an image directory. Use an ordinary OS webcam source (including a linked phone or DroidCam virtual camera) instead of changing recognition code.

On Windows, identify the available cameras with Device Manager or, if FFmpeg is installed, `ffmpeg -hide_banner -list_devices true -f dshow -i dummy`. The latter exits after listing devices. Device numbers are not guaranteed: use the index that actually opens the intended camera. USB debugging alone does not expose a webcam.

For a supported Android phone, follow [Microsoft's connected camera instructions](https://support.microsoft.com/en-us/windows/apps/phonelink/use-your-mobile-device-s-camera). In Windows Settings, Bluetooth & devices, Mobile devices, Manage devices, enable Use as a connected camera for the linked phone. Grant camera access on the phone only when ready to test. If the device does not offer that feature, use its supported webcam software, or record a short puzzle video and pass the file to the application. Do not assume the integrated laptop webcam and phone are interchangeable.

From the repository root:

```powershell
# English, example camera index 0
python -m ar_wordsearch --source 0 --backend dshow --words data/words.txt --output results/app
# Arabic, example alternate camera index 1 (verify actual index)
python -m ar_wordsearch --source 1 --backend dshow --words data/words_ar.txt --output results/arabic/live-check
# Recorded user-authorized test clip
python -m ar_wordsearch --source data/videos/puzzle.mp4 --words data/words_ar.txt --output results/arabic/live-check
```

Generate the Arabic printable sample with `python -m ar_wordsearch.recognition.arabic.demo`. The output is `results/arabic/demo/puzzle.png`. Use a separate target word list if testing a different puzzle.

For both languages: keep all four corners visible, use good light, hold still for initial reading, then tilt, move, partially cover and uncover the page. Confirm paths against known words, remove and replace the page, and record captured resolution and median FPS. Never count digital fixtures or a phone-screen experiment as independent printed-paper validation. Use Q to close the app.

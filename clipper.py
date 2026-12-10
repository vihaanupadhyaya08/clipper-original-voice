# Put this file in your repo at: .github/workflows/clips.yml
# Then: Actions tab > "Make clips" > Run workflow.
name: Make clips

on:
  workflow_dispatch:
    inputs:
      video_url:
        description: "Direct link, or public Google Drive link, to the video"
        required: true
      clips:
        description: "How many clips"
        default: "3"
      model:
        description: "Whisper model: tiny / base / small (bigger = slower)"
        default: "base"
      time_from:
        description: "Only use the video from here, e.g. 0:20:00 (optional)"
        default: ""
      time_to:
        description: "...until here, e.g. 0:50:00 (optional)"
        default: ""
      music_url:
        description: "Background music: Drive or direct link to an mp3 (optional)"
        default: ""
      music_volume:
        description: "Music loudness 0.05 (quiet) to 0.4 (loud)"
        default: "0.18"
      upload:
        description: "Upload to YouTube after making the clips (needs the 3 YT_ secrets)"
        type: boolean
        default: true
      privacy:
        description: "YouTube visibility (new Google projects force private anyway)"
        type: choice
        options:
          - private
          - unlisted
          - public
        default: private

jobs:
  clips:
    runs-on: ubuntu-latest
    timeout-minutes: 340
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install
        run: |
          sudo apt-get update
          sudo apt-get install -y ffmpeg
          pip install faster-whisper gdown

      - name: Download video
        env:
          URL: ${{ inputs.video_url }}
        run: |
          if echo "$URL" | grep -q "drive.google.com"; then
            ID=$(echo "$URL" | sed -nE 's#.*/d/([A-Za-z0-9_-]+).*#\1#p; s#.*[?&]id=([A-Za-z0-9_-]+).*#\1#p' | head -n1)
            [ -n "$ID" ] || { echo "Could not find the file ID in the Drive link"; exit 1; }
            gdown "$ID" -O movie.mp4
          else
            curl -L --fail -o movie.mp4 "$URL"
          fi
          ls -lh movie.mp4

      - name: Download music
        if: ${{ inputs.music_url != '' }}
        env:
          MUSIC_URL: ${{ inputs.music_url }}
        run: |
          if echo "$MUSIC_URL" | grep -q "drive.google.com"; then
            ID=$(echo "$MUSIC_URL" | sed -nE 's#.*/d/([A-Za-z0-9_-]+).*#\1#p; s#.*[?&]id=([A-Za-z0-9_-]+).*#\1#p' | head -n1)
            [ -n "$ID" ] || { echo "Could not find the file ID in the Drive link"; exit 1; }
            gdown "$ID" -O music.mp3
          else
            curl -L --fail -o music.mp3 "$MUSIC_URL"
          fi
          ls -lh music.mp3

      - name: Make clips
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
          CLIPS: ${{ inputs.clips }}
          MODEL: ${{ inputs.model }}
          TFROM: ${{ inputs.time_from }}
          TTO: ${{ inputs.time_to }}
          MVOL: ${{ inputs.music_volume }}
        run: |
          args=(movie.mp4 --clips "$CLIPS" --model "$MODEL" --out-dir clips)
          [ -n "$TFROM" ] && args+=(--from "$TFROM")
          [ -n "$TTO" ] && args+=(--to "$TTO")
          [ -f music.mp3 ] && args+=(--music music.mp3 --music-volume "$MVOL")
          python clipper.py "${args[@]}"

      - name: Save clips
        uses: actions/upload-artifact@v4
        with:
          name: clips
          path: clips/

      - name: Upload to YouTube
        if: ${{ inputs.upload }}
        continue-on-error: true
        env:
          YT_CLIENT_ID: ${{ secrets.YT_CLIENT_ID }}
          YT_CLIENT_SECRET: ${{ secrets.YT_CLIENT_SECRET }}
          YT_REFRESH_TOKEN: ${{ secrets.YT_REFRESH_TOKEN }}
          PRIVACY: ${{ inputs.privacy }}
        run: |
          if [ -z "$YT_REFRESH_TOKEN" ]; then
            echo "No YouTube secrets set, skipping upload. Clips are in the artifact."
            exit 0
          fi
          python clipper.py --upload-dir clips --privacy "$PRIVACY"

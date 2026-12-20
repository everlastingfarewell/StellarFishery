package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"sync"
	"time"

	"github.com/pion/webrtc/v4"
	"github.com/pion/webrtc/v4/pkg/media"
)

const browserHTML = `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>StellarFishery WebRTC Live View</title>
<style>
  body { margin:0; background:#09131a; color:#d8edf0; font-family:system-ui,sans-serif; display:flex; flex-direction:column; align-items:center; height:100vh; justify-content:center; }
  video { max-width:96vw; max-height:86vh; border:2px solid #48a4b0; border-radius:10px; background:#000; }
  .bar { margin-top:10px; font-size:14px; color:#9bd4dc; }
</style>
</head>
<body>
  <video id="v" autoplay playsinline muted></video>
  <div class="bar" id="status">Connecting WebRTC... (WASD=移动 方向键=视角 Enter/Space=A菜单 Esc=X返回 Tab=第三人称 F=开火/交互 R/C=升降)</div>
<script>
const v = document.getElementById('v');
const st = document.getElementById('status');
async function start() {
  const pc = new RTCPeerConnection();
  pc.addTransceiver('video', {direction: 'recvonly'});
  pc.ontrack = (e) => { v.srcObject = e.streams[0]; st.textContent = 'WebRTC Connected (Live 1024x768 GPU Stream)'; };
  const dc = pc.createDataChannel('browser-input');
  const sendKey = (down, code) => { if (dc.readyState === 'open') dc.send(JSON.stringify({t:'key', down, code})); };
  window.addEventListener('keydown', (e) => { if (!e.repeat) { sendKey(true, e.code); } if (['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space','Tab'].includes(e.code)) e.preventDefault(); });
  window.addEventListener('keyup', (e) => sendKey(false, e.code));
  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);
  await new Promise(r => { if (pc.iceGatheringState === 'complete') r(); else pc.onicegatheringstatechange = () => { if (pc.iceGatheringState === 'complete') r(); }; });
  const resp = await fetch('/browser-offer', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(pc.localDescription)});
  const ans = await resp.json();
  await pc.setRemoteDescription(ans);
}
start().catch(e => { st.textContent = 'WebRTC error: ' + e; });
</script>
</body>
</html>`

func main() {
	brickURL := flag.String("brick", "http://127.0.0.1:8090/offer", "Brick Pro WebRTC signaling URL (empty to disable)")
	webAddr := flag.String("web", "127.0.0.1:8088", "Optional browser WebRTC viewer HTTP address")
	width := flag.Int("width", 1024, "input RGBA frame width")
	height := flag.Int("height", 768, "input RGBA frame height")
	fps := flag.Int("fps", 30, "target video framerate")
	bitrate := flag.String("bitrate", "5M", "H.264 target bitrate")
	flag.Parse()

	log.SetOutput(os.Stderr)

	var se webrtc.SettingEngine
	se.SetNetworkTypes([]webrtc.NetworkType{
		webrtc.NetworkTypeTCP4,
		webrtc.NetworkTypeUDP4,
	})
	se.SetIncludeLoopbackCandidate(true)

	me := &webrtc.MediaEngine{}
	if err := me.RegisterCodec(webrtc.RTPCodecParameters{
		RTPCodecCapability: webrtc.RTPCodecCapability{
			MimeType:    webrtc.MimeTypeH264,
			ClockRate:   90000,
			SDPFmtpLine: "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f",
		},
		PayloadType: 96,
	}, webrtc.RTPCodecTypeVideo); err != nil {
		log.Fatalf("register h264: %v", err)
	}
	api := webrtc.NewAPI(webrtc.WithSettingEngine(se), webrtc.WithMediaEngine(me))

	// Shared H.264 video track fanned out to Brick Pro + any connected web browsers!
	videoTrack, err := webrtc.NewTrackLocalStaticSample(
		webrtc.RTPCodecCapability{
			MimeType:    webrtc.MimeTypeH264,
			ClockRate:   90000,
			SDPFmtpLine: "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f",
		}, "video", "stellar-gpu",
	)
	if err != nil {
		log.Fatalf("create track: %v", err)
	}

	var outMu sync.Mutex
	emitInput := func(text string) {
		outMu.Lock()
		_, _ = fmt.Fprintln(os.Stdout, text)
		outMu.Unlock()
	}

	// Optional browser WebRTC viewer + keyboard input
	if *webAddr != "" {
		mux := http.NewServeMux()
		mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			_, _ = io.WriteString(w, browserHTML)
		})
		mux.HandleFunc("/browser-offer", func(w http.ResponseWriter, r *http.Request) {
			var offer webrtc.SessionDescription
			if err := json.NewDecoder(r.Body).Decode(&offer); err != nil {
				http.Error(w, err.Error(), 400)
				return
			}
			pc, err := api.NewPeerConnection(webrtc.Configuration{})
			if err != nil {
				http.Error(w, err.Error(), 500)
				return
			}
			if _, err := pc.AddTrack(videoTrack); err != nil {
				http.Error(w, err.Error(), 500)
				return
			}
			pc.OnDataChannel(func(dc *webrtc.DataChannel) {
				dc.OnMessage(func(msg webrtc.DataChannelMessage) {
					if msg.IsString {
						emitInput(string(msg.Data))
					}
				})
			})
			if err := pc.SetRemoteDescription(offer); err != nil {
				http.Error(w, err.Error(), 500)
				return
			}
			ans, err := pc.CreateAnswer(nil)
			if err != nil {
				http.Error(w, err.Error(), 500)
				return
			}
			gather := webrtc.GatheringCompletePromise(pc)
			if err := pc.SetLocalDescription(ans); err != nil {
				http.Error(w, err.Error(), 500)
				return
			}
			<-gather
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(pc.LocalDescription())
		})
		go func() {
			log.Printf("[RELAY] Browser WebRTC preview: http://%s", *webAddr)
			_ = http.ListenAndServe(*webAddr, mux)
		}()
	}

	// Connect to TrimUI Brick Pro WebRTC client if URL provided
	var brickPC *webrtc.PeerConnection
	if *brickURL != "" {
		pc, err := api.NewPeerConnection(webrtc.Configuration{})
		if err != nil {
			log.Fatalf("create brick pc: %v", err)
		}
		brickPC = pc
		defer pc.Close()

		if _, err := pc.AddTrack(videoTrack); err != nil {
			log.Fatalf("add track: %v", err)
		}
		dc, err := pc.CreateDataChannel("input", nil)
		if err != nil {
			log.Fatalf("create dc: %v", err)
		}
		dc.OnOpen(func() {
			log.Printf("[RELAY] Brick Pro WebRTC DataChannel OPEN")
			emitInput(`{"t":"connected"}`)
		})
		dc.OnMessage(func(msg webrtc.DataChannelMessage) {
			if msg.IsString {
				emitInput(string(msg.Data))
			}
		})
		pc.OnICEConnectionStateChange(func(s webrtc.ICEConnectionState) {
			log.Printf("[RELAY] Brick Pro ICE state: %s", s)
		})

		offer, err := pc.CreateOffer(nil)
		if err != nil {
			log.Fatalf("create offer: %v", err)
		}
		gather := webrtc.GatheringCompletePromise(pc)
		if err := pc.SetLocalDescription(offer); err != nil {
			log.Fatalf("set local desc: %v", err)
		}
		<-gather

		var answer webrtc.SessionDescription
		var postErr error
		payload, _ := json.Marshal(pc.LocalDescription())
		for attempt := 0; attempt < 25; attempt++ {
			resp, err := http.Post(*brickURL, "application/json", bytes.NewReader(payload))
			if err == nil {
				postErr = json.NewDecoder(resp.Body).Decode(&answer)
				_ = resp.Body.Close()
				if postErr == nil {
					break
				}
			} else {
				postErr = err
			}
			time.Sleep(200 * time.Millisecond)
		}
		if postErr != nil {
			log.Fatalf("[RELAY] Failed to signal Brick Pro at %s: %v", *brickURL, postErr)
		}
		if err := pc.SetRemoteDescription(answer); err != nil {
			log.Fatalf("[RELAY] set remote desc: %v", err)
		}
		log.Printf("[RELAY] Signaled Brick Pro successfully")
	}
	_ = brickPC

	// Spawn low-latency H.264 encoder reading raw RGBA frames from our stdin
	cmd := exec.Command("ffmpeg",
		"-hide_banner", "-loglevel", "error",
		"-f", "rawvideo", "-pix_fmt", "rgba",
		"-s", fmt.Sprintf("%dx%d", *width, *height),
		"-r", fmt.Sprintf("%d", *fps),
		"-i", "pipe:0",
		"-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
		"-profile:v", "baseline", "-level", "3.1",
		"-x264-params", fmt.Sprintf("sliced-threads=1:keyint=%d:min-keyint=%d:bframes=0:repeat-headers=1", *fps, *fps),
		"-b:v", *bitrate, "-maxrate", *bitrate, "-bufsize", "1M",
		"-pix_fmt", "yuv420p", "-f", "h264", "pipe:1",
	)
	cmd.Stdin = os.Stdin
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		log.Fatalf("ffmpeg stdout: %v", err)
	}
	if err := cmd.Start(); err != nil {
		log.Fatalf("ffmpeg start: %v", err)
	}

	frameDur := time.Second / time.Duration(*fps)
	reader := bufio.NewReaderSize(stdout, 512*1024)
	buf := make([]byte, 64*1024)
	startCode := []byte{0, 0, 0, 1}
	var pending []byte
	frames := 0
	tStart := time.Now()

	flushNALU := func(nalu []byte) {
		if len(nalu) <= 4 {
			return
		}
		nalType := nalu[4] & 0x1F
		dur := time.Duration(0)
		if nalType == 1 || nalType == 5 {
			dur = frameDur
			frames++
			if frames%150 == 0 {
				log.Printf("[RELAY] Streamed %d frames (%.1f fps)", frames, float64(frames)/time.Since(tStart).Seconds())
			}
		}
		_ = videoTrack.WriteSample(media.Sample{
			Data:     nalu,
			Duration: dur,
		})
	}

	for {
		n, err := reader.Read(buf)
		if n > 0 {
			pending = append(pending, buf[:n]...)
			for len(pending) > 4 {
				idx := bytes.Index(pending[4:], startCode)
				if idx < 0 {
					break
				}
				nalu := make([]byte, idx+4)
				copy(nalu, pending[:idx+4])
				pending = pending[idx+4:]
				flushNALU(nalu)
			}
		}
		if err != nil {
			if len(pending) > 4 {
				flushNALU(pending)
			}
			break
		}
	}
	_ = cmd.Wait()
	log.Printf("[RELAY] Stream closed after %d frames", frames)
}

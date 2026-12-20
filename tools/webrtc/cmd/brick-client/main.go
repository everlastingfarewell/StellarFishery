package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"github.com/pion/rtp/codecs"
	"github.com/pion/webrtc/v4"
)

const (
	jsIocGAxMap  = 0x80406A32
	jsIocGAxes   = 0x80016A11
	jsIocGBtns   = 0x80016A12
	jsIocGBtnMap = 0x84006A34
)

type InputPacket struct {
	Type      string `json:"t"`
	AxisMap   []int  `json:"ax,omitempty"`
	ButtonMap []int  `json:"bt,omitempty"`
	Kind      uint8  `json:"k,omitempty"`
	Number    uint8  `json:"n,omitempty"`
	Value     int16  `json:"v,omitempty"`
}

func openJoystick(path string) (*os.File, []int, []int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, nil, err
	}
	var axisCount byte
	syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), jsIocGAxes, uintptr(unsafe.Pointer(&axisCount)))
	var rawAx [256]byte
	syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), jsIocGAxMap, uintptr(unsafe.Pointer(&rawAx[0])))
	axMap := make([]int, int(axisCount))
	for i := range axMap {
		axMap[i] = int(rawAx[i])
	}

	var btnCount byte
	syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), jsIocGBtns, uintptr(unsafe.Pointer(&btnCount)))
	var rawBtn [512]uint16
	syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), jsIocGBtnMap, uintptr(unsafe.Pointer(&rawBtn[0])))
	btnMap := make([]int, int(btnCount))
	for i := range btnMap {
		btnMap[i] = int(rawBtn[i])
	}
	return f, axMap, btnMap, nil
}

// findProcessPIDs scans /proc for processes whose comm equals targetName.
func findProcessPIDs(targetName string) []int {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil
	}
	var pids []int
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		pid, err := strconv.Atoi(e.Name())
		if err != nil {
			continue
		}
		comm, err := os.ReadFile(filepath.Join("/proc", e.Name(), "comm"))
		if err != nil {
			continue
		}
		if strings.TrimSpace(string(comm)) == targetName {
			pids = append(pids, pid)
		}
	}
	return pids
}

func pauseMainUI() func() {
	pids := findProcessPIDs("MainUI")
	for _, pid := range pids {
		if err := syscall.Kill(pid, syscall.SIGSTOP); err == nil {
			log.Printf("[BRICK] Paused MainUI (pid=%d) for exclusive /dev/fb0", pid)
		}
	}
	_ = os.WriteFile("/tmp/stay_awake", []byte("1\n"), 0644)
	var once sync.Once
	return func() {
		once.Do(func() {
			_ = os.Remove("/tmp/stay_awake")
			for _, pid := range pids {
				_ = syscall.Kill(pid, syscall.SIGCONT)
			}
			if len(pids) > 0 {
				log.Printf("[BRICK] Resumed MainUI (%v)", pids)
			}
		})
	}
}

func main() {
	httpAddr := flag.String("http", "0.0.0.0:8090", "signaling HTTP listen address")
	icePort := flag.Int("ice-tcp-port", 8091, "ICE-TCP passive port (for adb forward)")
	advertiseIP := flag.String("advertise-ip", "127.0.0.1", "NAT 1:1 IP advertised for ICE-TCP (127.0.0.1 for USB adb forward, or Wi-Fi IP)")
	width := flag.Int("width", 1024, "framebuffer width")
	height := flag.Int("height", 768, "framebuffer height")
	jsPath := flag.String("js", "/dev/input/js0", "joystick device path")
	flag.Parse()

	// Pause TrimUI MainUI so it stops fighting /dev/fb0 and stealing joystick input.
	resumeUI := pauseMainUI()
	defer resumeUI()

	fb, err := os.OpenFile("/dev/fb0", os.O_RDWR, 0)
	if err != nil {
		log.Fatalf("open /dev/fb0: %v", err)
	}
	defer fb.Close()

	strideBytes, err := os.ReadFile("/sys/class/graphics/fb0/stride")
	if err != nil {
		log.Fatalf("read fb0 stride: %v", err)
	}
	var stride int
	fmt.Sscanf(string(strideBytes), "%d", &stride)

	var vinfo [40]uint32
	syscall.Syscall(syscall.SYS_IOCTL, fb.Fd(), 0x4600, uintptr(unsafe.Pointer(&vinfo[0])))
	fbW := int(vinfo[0])
	fbH := int(vinfo[1])
	if fbW == 0 {
		fbW, fbH = *width, *height
	}
	frameSz := fbW * fbH * 4
	fbMap, err := syscall.Mmap(int(fb.Fd()), 0, stride*int(vinfo[3]),
		syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		log.Fatalf("mmap fb0: %v", err)
	}
	defer syscall.Munmap(fbMap)
	log.Printf("[BRICK] Framebuffer %dx%d stride=%d", fbW, fbH, stride)

	// Open joystick once and broadcast to active DataChannel
	jsFile, axMap, btnMap, jsErr := openJoystick(*jsPath)
	if jsErr != nil {
		log.Printf("[BRICK] Joystick warning (%s): %v", *jsPath, jsErr)
	} else {
		defer jsFile.Close()
		log.Printf("[BRICK] Joystick axes=%v buttons=%v", axMap, btnMap)
	}

	var dcMu sync.Mutex
	var activeDC *webrtc.DataChannel
	var quitCh = make(chan struct{})
	var quitOnce sync.Once
	triggerQuit := func() {
		quitOnce.Do(func() { close(quitCh) })
	}

	sendJSON := func(dc *webrtc.DataChannel, pkt InputPacket) {
		if dc == nil {
			return
		}
		if b, err := json.Marshal(pkt); err == nil {
			_ = dc.SendText(string(b))
		}
	}

	if jsFile != nil {
		go func() {
			raw := make([]byte, 8)
			for {
				if _, err := io.ReadFull(jsFile, raw); err != nil {
					return
				}
				val := int16(binary.LittleEndian.Uint16(raw[4:6]))
				kind := raw[6]
				num := raw[7]
				// MODE button (316) exits client cleanly if held/pressed while disconnected
				if (kind&0x7F) == 1 && val != 0 && int(num) < len(btnMap) && btnMap[num] == 316 {
					dcMu.Lock()
					dc := activeDC
					dcMu.Unlock()
					if dc != nil {
						sendJSON(dc, InputPacket{Type: "ev", Kind: kind, Number: num, Value: val})
					}
					time.Sleep(100 * time.Millisecond)
					triggerQuit()
					return
				}
				dcMu.Lock()
				dc := activeDC
				dcMu.Unlock()
				if dc != nil && dc.ReadyState() == webrtc.DataChannelStateOpen {
					sendJSON(dc, InputPacket{Type: "ev", Kind: kind, Number: num, Value: val})
				}
			}
		}()
	}

	// Setup pion/webrtc with ICE-TCP (for USB adb forward) + UDP4 (for Wi-Fi)
	tcpListener, err := net.ListenTCP("tcp", &net.TCPAddr{IP: net.IPv4(0, 0, 0, 0), Port: *icePort})
	if err != nil {
		log.Fatalf("listen ice-tcp :%d: %v", *icePort, err)
	}
	tcpMux := webrtc.NewICETCPMux(nil, tcpListener, 64)

	var se webrtc.SettingEngine
	se.SetICETCPMux(tcpMux)
	se.SetNetworkTypes([]webrtc.NetworkType{
		webrtc.NetworkTypeTCP4,
		webrtc.NetworkTypeUDP4,
	})
	se.SetIncludeLoopbackCandidate(true)
	if *advertiseIP != "" {
		se.SetNAT1To1IPs([]string{*advertiseIP}, webrtc.ICECandidateTypeHost)
	}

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

	var pcMu sync.Mutex
	var currentPC *webrtc.PeerConnection
	var framesShown atomic.Int64

	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, "ok frames=%d\n", framesShown.Load())
	})
	mux.HandleFunc("/offer", func(w http.ResponseWriter, r *http.Request) {
		var offer webrtc.SessionDescription
		if err := json.NewDecoder(r.Body).Decode(&offer); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		pcMu.Lock()
		if currentPC != nil {
			_ = currentPC.Close()
		}
		pc, err := api.NewPeerConnection(webrtc.Configuration{})
		if err != nil {
			pcMu.Unlock()
			http.Error(w, err.Error(), 500)
			return
		}
		currentPC = pc
		pcMu.Unlock()

		pc.OnICEConnectionStateChange(func(s webrtc.ICEConnectionState) {
			log.Printf("[BRICK] ICE state: %s", s)
			if s == webrtc.ICEConnectionStateFailed || s == webrtc.ICEConnectionStateClosed {
				dcMu.Lock()
				activeDC = nil
				dcMu.Unlock()
			}
		})

		pc.OnDataChannel(func(dc *webrtc.DataChannel) {
			log.Printf("[BRICK] DataChannel: %s", dc.Label())
			dc.OnOpen(func() {
				dcMu.Lock()
				activeDC = dc
				dcMu.Unlock()
				if jsFile != nil {
					sendJSON(dc, InputPacket{Type: "map", AxisMap: axMap, ButtonMap: btnMap})
				}
			})
			dc.OnMessage(func(msg webrtc.DataChannelMessage) {
				if msg.IsString && string(msg.Data) == "ping" {
					_ = dc.SendText("pong")
				}
			})
		})

		pc.OnTrack(func(track *webrtc.TrackRemote, _ *webrtc.RTPReceiver) {
			log.Printf("[BRICK] Video track: %s", track.Codec().MimeType)
			cmd := exec.Command("ffmpeg",
				"-hide_banner", "-loglevel", "error",
				"-probesize", "32", "-analyzeduration", "0",
				"-thread_type", "slice", "-threads", "4",
				"-flags", "low_delay", "-fflags", "nobuffer+discardcorrupt",
				"-f", "h264", "-i", "pipe:0",
				"-s", fmt.Sprintf("%dx%d", fbW, fbH),
				"-f", "rawvideo", "-pix_fmt", "bgra", "pipe:1",
			)
			ffIn, err := cmd.StdinPipe()
			if err != nil {
				log.Printf("[BRICK] stdin pipe err: %v", err)
				return
			}
			ffOut, err := cmd.StdoutPipe()
			if err != nil {
				log.Printf("[BRICK] stdout pipe err: %v", err)
				return
			}
			if err := cmd.Start(); err != nil {
				log.Printf("[BRICK] ffmpeg start err: %v", err)
				return
			}
			go func() {
				buf := make([]byte, frameSz)
				start := time.Now()
				var localInfo [40]uint32
				for {
					if _, err := io.ReadFull(ffOut, buf); err != nil {
						return
					}
					syscall.Syscall(syscall.SYS_IOCTL, fb.Fd(), 0x4600, uintptr(unsafe.Pointer(&localInfo[0])))
					off := int(localInfo[5])*stride + int(localInfo[4])*4
					if stride == fbW*4 && off+frameSz <= len(fbMap) {
						copy(fbMap[off:off+frameSz], buf)
					} else if off >= 0 {
						rowBytes := fbW * 4
						for y := 0; y < fbH; y++ {
							pos := off + y*stride
							if pos+rowBytes <= len(fbMap) {
								copy(fbMap[pos:pos+rowBytes], buf[y*rowBytes:(y+1)*rowBytes])
							}
						}
					}
					n := framesShown.Add(1)
					if n == 1 {
						log.Printf("[BRICK] First frame live in %v", time.Since(start))
					} else if n%60 == 0 {
						log.Printf("[BRICK] Displayed %d frames (%.1f fps)", n, float64(n)/time.Since(start).Seconds())
					}
				}
			}()

			depack := &codecs.H264Packet{}
			annexB := []byte{0, 0, 0, 1}
			shortStart := []byte{0, 0, 1}
			for {
				pkt, _, err := track.ReadRTP()
				if err != nil {
					_ = ffIn.Close()
					_ = cmd.Wait()
					return
				}
				payload, err := depack.Unmarshal(pkt.Payload)
				if err != nil || len(payload) == 0 {
					continue
				}
				if !bytes.HasPrefix(payload, annexB) && !bytes.HasPrefix(payload, shortStart) {
					_, _ = ffIn.Write(annexB)
				}
				_, _ = ffIn.Write(payload)
			}
		})

		if err := pc.SetRemoteDescription(offer); err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		answer, err := pc.CreateAnswer(nil)
		if err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		gatherComplete := webrtc.GatheringCompletePromise(pc)
		if err := pc.SetLocalDescription(answer); err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		<-gatherComplete
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(pc.LocalDescription())
	})

	srv := &http.Server{Addr: *httpAddr, Handler: mux}
	go func() {
		log.Printf("[BRICK] WebRTC client ready on http://%s (ICE-TCP :%d, advertise=%s)",
			*httpAddr, *icePort, *advertiseIP)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Printf("[BRICK] http err: %v", err)
		}
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	select {
	case <-sigCh:
	case <-quitCh:
	}
	_ = srv.Close()
	pcMu.Lock()
	if currentPC != nil {
		_ = currentPC.Close()
	}
	pcMu.Unlock()
	log.Printf("[BRICK] Exiting after %d frames", framesShown.Load())
}

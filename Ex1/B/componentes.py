import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from scipy.interpolate import CubicSpline
from simple_pid import PID as SimplePID
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera


class PID:
    """Adaptador para simple-pid: setpoint dinâmico, output_limits e dt explícito."""
    def __init__(self, kp, ki, kd, low=-1.0, high=1.0):
        self.controller = SimplePID(
            Kp=float(kp), Ki=float(ki), Kd=float(kd),
            setpoint=0.0, output_limits=(float(low), float(high)),
            sample_time=None
        )

    def reset(self):
        self.controller.reset()

    def update(self, setpoint, measurement, dt):
        self.controller.setpoint = float(setpoint)
        return float(self.controller(float(measurement), dt=max(float(dt), 1e-4)))


class TP1LaneDetector:
    """Adaptação do TP1-3a/3b. Recalibrar os quatro pontos BEV para a câmera MetaDrive."""
    def __init__(self):
        self.previous_left = None
        self.previous_right = None
        self.alpha = 0.25
        self.src_ratio = [(0.44,0.63),(0.56,0.63),(0.88,0.94),(0.16,0.94)]
        self.dst_ratio = [(0.22,0.0),(0.78,0.0),(0.78,1.0),(0.22,1.0)]

    def reset(self):
        self.previous_left = None
        self.previous_right = None

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        src = np.float32([[x*w,y*h] for x,y in self.src_ratio])
        dst = np.float32([[x*w,y*h] for x,y in self.dst_ratio])
        M = cv2.getPerspectiveTransform(src,dst)
        Minv = cv2.getPerspectiveTransform(dst,src)
        bev = cv2.warpPerspective(frame_bgr,M,(w,h))
        hls = cv2.cvtColor(bev,cv2.COLOR_BGR2HLS)
        H,L,S = [hls[:,:,i].astype(np.int32) for i in range(3)]
        gray = cv2.cvtColor(bev,cv2.COLOR_BGR2GRAY)
        sobel = np.abs(cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3))
        med = float(np.median(L[L>0])) if np.any(L>0) else 100.0
        borda = cv2.dilate(((L>=med+35)&(S<=60)&(sobel>=20)).astype(np.uint8),np.ones((3,3),np.uint8))>0
        branco = borda&(L>=med+25)&(S<=60)
        amarelo = (H>=15)&(H<=30)&(S>=90)&(L>=70)
        mask = np.uint8((branco|amarelo)*255)
        edges = cv2.Canny(mask,50,150)
        lines = cv2.HoughLinesP(edges,1,np.pi/180,25,minLineLength=25,maxLineGap=60)
        ys,xs = np.nonzero(mask)
        mid = w//2
        hist = np.sum(mask[h//2:,:]>0,axis=0)
        margem = int(.06*w)
        pk_l = int(np.argmax(hist[int(w*.05):mid]))+int(w*.05)
        pk_r = int(np.argmax(hist[mid:int(w*.95)]))+mid
        left = (np.abs(xs-pk_l)<margem)&(xs<mid)
        right = (np.abs(xs-pk_r)<margem)&(xs>=mid)
        left_fit = self.previous_left
        right_fit = self.previous_right
        if int(left.sum()) > 60:
            fit = np.polyfit(ys[left],xs[left],2)
            left_fit = fit if left_fit is None else self.alpha*fit+(1-self.alpha)*left_fit
            self.previous_left = left_fit
        if int(right.sum()) > 60:
            fit = np.polyfit(ys[right],xs[right],2)
            right_fit = fit if right_fit is None else self.alpha*fit+(1-self.alpha)*right_fit
            self.previous_right = right_fit
        if left_fit is None or right_fit is None:
            return {"valid":False,"offset_norm":None,"lane_width_px":None,
                    "curvature_px":None,"mask":mask,"bev":bev,"overlay":frame_bgr.copy(),
                    "hough_count":0 if lines is None else len(lines)}
        y_eval = h-1
        xl = float(np.polyval(left_fit,y_eval))
        xr = float(np.polyval(right_fit,y_eval))
        lane_width = xr-xl
        if not (0.20*w < lane_width < 0.90*w):
            return {"valid":False,"offset_norm":None,"lane_width_px":None,
                    "curvature_px":None,"mask":mask,"bev":bev,"overlay":frame_bgr.copy(),
                    "hough_count":0 if lines is None else len(lines)}
        center = (xl+xr)/2.0
        offset_px = w/2.0-center
        offset_norm = offset_px/lane_width
        # Curvatura em coordenadas de imagem: não converter para metros sem calibração da câmera MetaDrive.
        def curvature_px(fit):
            a,b=fit[0],fit[1]
            return ((1+(2*a*y_eval+b)**2)**1.5)/(2*abs(a)+1e-7)
        curv = float(min(9999.0,(curvature_px(left_fit)+curvature_px(right_fit))/2))
        plot_y=np.linspace(0,h-1,h)
        lx=np.polyval(left_fit,plot_y); rx=np.polyval(right_fit,plot_y)
        warp=np.zeros((h,w,3),dtype=np.uint8)
        pts_l=np.array([np.transpose(np.vstack([lx,plot_y]))])
        pts_r=np.array([np.flipud(np.transpose(np.vstack([rx,plot_y])))])
        pts=np.hstack((pts_l,pts_r))
        cv2.fillPoly(warp,np.int_([pts]),(0,180,0))
        cv2.polylines(warp,np.int_([pts_l]),False,(0,0,255),3)
        cv2.polylines(warp,np.int_([pts_r]),False,(255,0,0),3)
        overlay=cv2.addWeighted(frame_bgr,1.0,cv2.warpPerspective(warp,Minv,(w,h)),.35,0)
        return {"valid":True,"offset_norm":float(offset_norm),"lane_width_px":float(lane_width),
                "curvature_px":curv,"mask":mask,"bev":bev,"overlay":overlay,
                "hough_count":0 if lines is None else len(lines)}


class YOLOTrafficDetector:
    """YOLOv8n para pessoas e usuários viários; caixa 2D é risco visual, não distância métrica."""
    CLASS_IDS = [0,1,2,3,5,7]
    def __init__(self, weights="yolov8n.pt", imgsz=416, conf=.25, device="auto"):
        self.model=YOLO(weights)
        self.imgsz=int(imgsz); self.conf=float(conf)
        self.device=(0 if torch.cuda.is_available() else "cpu") if device=="auto" else device
        self.names=self.model.names
        self.model.predict(np.zeros((360,640,3),dtype=np.uint8),imgsz=self.imgsz,
                           classes=self.CLASS_IDS,device=self.device,verbose=False)

    def detect(self, frame):
        result=self.model.predict(frame,imgsz=self.imgsz,conf=self.conf,
                                  classes=self.CLASS_IDS,device=self.device,verbose=False)[0]
        detections=[]
        for box in result.boxes:
            x1,y1,x2,y2=[float(v) for v in box.xyxy[0].tolist()]
            cid=int(box.cls[0]); score=float(box.conf[0])
            detections.append({"class_id":cid,"class":self.names[cid],"confidence":score,
                               "box":[x1,y1,x2,y2]})
        return detections

    def annotate(self, frame, detections):
        out=frame.copy()
        for d in detections:
            x1,y1,x2,y2=map(int,d["box"])
            cv2.rectangle(out,(x1,y1),(x2,y2),(0,200,255),2)
            cv2.putText(out,f'{d["class"]} {d["confidence"]:.2f}',(x1,max(18,y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX,.45,(0,200,255),1,cv2.LINE_AA)
        return out


def assess_hazards(detections, width, height):
    people=[]
    vehicles=[]
    for d in detections:
        x1,y1,x2,y2=d["box"]
        cx=((x1+x2)/2)/width
        bottom=y2/height
        area=((x2-x1)*(y2-y1))/(width*height)
        item={**d,"cx":cx,"bottom":bottom,"area":area}
        if d["class"]=="person":
            people.append(item)
        elif d["class"] in ("car","truck","bus","motorcycle","bicycle"):
            vehicles.append(item)
    pedestrian_close=any(.18<=p["cx"]<=.82 and p["bottom"]>.48 and p["area"]>.003 for p in people)
    front_vehicle=any(.34<=v["cx"]<=.66 and v["bottom"]>.56 and v["area"]>.008 for v in vehicles)
    left_blocked=any(v["cx"]<.43 and v["bottom"]>.48 and v["area"]>.004 for v in vehicles+people)
    right_blocked=any(v["cx"]>.57 and v["bottom"]>.48 and v["area"]>.004 for v in vehicles+people)
    return {"pedestrian_close":pedestrian_close,"front_vehicle":front_vehicle,
            "left_clear":not left_blocked,"right_clear":not right_blocked,
            "vehicle_count":len(vehicles),"person_count":len(people)}


class LaneChangeProfile:
    """Referência lateral suave em unidades de largura de faixa."""
    def __init__(self):
        self.active=False; self.start_step=0; self.duration=45; self.spline=None
    def start(self,current,target,step,duration=45):
        self.start_step=step; self.duration=duration
        self.spline=CubicSpline([0,.5,1],[current,(current+target)/2,target],
                                bc_type=((1,0),(1,0)))
        self.active=True
    def value(self,step):
        if not self.active or self.spline is None: return 0.0
        t=float(np.clip((step-self.start_step)/max(1,self.duration),0,1))
        value=float(self.spline(t))
        if t>=1: self.active=False
        return value


class DecisionFSM:
    """FSM de três estados conforme o enunciado; emergência tem prioridade."""
    def __init__(self):
        self.state="SEGUIR_FAIXA"; self.enter_step=0; self.last_clear_step=0
        self.target_shift=0.0; self.lane_change=LaneChangeProfile()
        self.lane_loss_count=0; self.clear_count=0

    def update(self, hazards, lane, step):
        self.lane_loss_count=0 if lane["valid"] else self.lane_loss_count+1
        severe_lane_error=lane["valid"] and abs(lane["offset_norm"])>.62
        if hazards["pedestrian_close"] or severe_lane_error or self.lane_loss_count>=4:
            self.state="FREAR"; self.clear_count=0
            return self.state,0.0,"risco frontal/pedestre ou percepção de faixa inválida"
        if self.state=="FREAR":
            if not hazards["front_vehicle"] and not hazards["pedestrian_close"] and lane["valid"]:
                self.clear_count+=1
            else:
                self.clear_count=0
            if self.clear_count>=12:
                self.state="SEGUIR_FAIXA"; self.enter_step=step
            else:
                return self.state,0.0,"aguardando condição estável para retomar"
        if self.state=="ULTRAPASSAR":
            if step-self.enter_step < 65 and hazards["front_vehicle"]:
                target=self.lane_change.value(step)
                return self.state,target,"manobra lateral temporizada; validar lacuna no simulador"
            self.state="SEGUIR_FAIXA"; self.enter_step=step
            self.lane_change.active=False
        if hazards["front_vehicle"]:
            if hazards["left_clear"]:
                shift=-0.75
            elif hazards["right_clear"]:
                shift=0.75
            else:
                self.state="FREAR"; self.clear_count=0
                return self.state,0.0,"obstáculo frontal sem lacuna lateral visualmente livre"
            current=lane["offset_norm"] if lane["valid"] else 0.0
            self.lane_change.start(current,shift,step)
            self.state="ULTRAPASSAR"; self.enter_step=step
            return self.state,self.lane_change.value(step),"obstáculo frontal; iniciar desvio didático"
        return "SEGUIR_FAIXA",0.0,"faixa e corredor frontal sem risco visual próximo"


def collision_flags(info, agent):
    keys=("crash_vehicle","crash_object","crash_human","crash_building","crash_sidewalk")
    return {k:bool(info.get(k,False) or getattr(agent,k,False)) for k in keys}


class ScreenRecorder:
    """Captura o desktop; mantenha a janela do MetaDrive visível e em primeiro plano."""
    def __init__(self,path,fps=20):
        from mss import mss
        self.sct=mss()
        self.monitor=self.sct.monitors[1]
        size=(self.monitor["width"],self.monitor["height"])
        self.writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,size)
        if not self.writer.isOpened():
            raise RuntimeError("Não foi possível abrir VideoWriter para a gravação de tela.")
    def write(self):
        frame=np.asarray(self.sct.grab(self.monitor))
        self.writer.write(cv2.cvtColor(frame,cv2.COLOR_BGRA2BGR))
    def close(self):
        self.writer.release()
        self.sct.close()


def frame_from_observation(obs):
    image = np.asarray(obs["image"])
    if image.ndim == 4:
        image = image[..., -1]
    image = image[..., :3]
    if np.issubdtype(image.dtype, np.floating):
        image = image * (255.0 if image.max() <= 1.01 else 1.0)
    return np.ascontiguousarray(np.clip(image, 0, 255).astype(np.uint8))


class FluxoOptico:
    def __init__(self, dt):
        self.dt = dt
        self.cinza_ant = None
        self.lk = dict(winSize=(15, 15), maxLevel=2,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, .03))

    def reset(self):
        self.cinza_ant = None

    def estimar(self, frame, deteccoes):
        cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = {"expansao_s": 0.0, "ttc_visual_s": float("inf"), "fluxo_px": 0.0, "pontos": 0, "vetores": []}
        veic = [d for d in deteccoes if d["class"] in ("car", "truck", "bus")]
        if self.cinza_ant is not None and veic:
            x1, y1, x2, y2 = map(int, max(veic, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))["box"])
            mask = np.zeros_like(cinza)
            mask[max(0, y1):y2, max(0, x1):x2] = 255
            p0 = cv2.goodFeaturesToTrack(self.cinza_ant, maxCorners=40, qualityLevel=.05, minDistance=4, mask=mask)
            if p0 is not None and len(p0) >= 4:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.cinza_ant, cinza, p0, None, **self.lk)
                ok = st.reshape(-1) == 1
                a, b = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
                if len(a) >= 4:
                    da = np.linalg.norm(a - a.mean(0), axis=1).mean()
                    db = np.linalg.norm(b - b.mean(0), axis=1).mean()
                    e = (db / max(da, 1e-6) - 1.0) / self.dt
                    res.update(expansao_s=float(e), pontos=int(len(a)),
                               fluxo_px=float(np.linalg.norm(b - a, axis=1).mean()),
                               ttc_visual_s=float(1.0 / e) if e > 1e-3 else float("inf"),
                               vetores=list(zip(a, b)))
        self.cinza_ant = cinza
        return res


def criar_ambiente(render, steps, seed, episodios, largura=640, altura=360, densidade=0.10):
    return MetaDriveEnv({
        "use_render": bool(render), "image_observation": True, "norm_pixel": False, "stack_size": 1,
        "sensors": {"rgb_camera": (RGBCamera, largura, altura)},
        "vehicle_config": {"image_source": "rgb_camera"},
        "traffic_density": float(densidade), "horizon": int(steps), "start_seed": int(seed),
        "num_scenarios": max(1024, episodios * 4), "decision_repeat": 5, "physics_world_step_size": .02,
        "log_level": 50, "crash_vehicle_done": False, "crash_object_done": False, "crash_human_done": False,
        "out_of_road_done": False, "on_continuous_line_done": False, "out_of_route_done": False})

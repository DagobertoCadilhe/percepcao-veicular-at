import argparse, csv, json, time
from pathlib import Path
import cv2
import numpy as np
from componentes import (PID, TP1LaneDetector, YOLOTrafficDetector, assess_hazards, DecisionFSM,
                         frame_from_observation, collision_flags, ScreenRecorder, criar_ambiente)


def create_environment(args):
    return criar_ambiente(args.render, args.steps, args.seed, args.episodes, args.width, args.height,
                          args.traffic_density)


PERDA_CURTA = 3
PERDA_MRM = 50
V_DEGRADADO = 2.0
DISCORDANCIA_MAX = 0.35


def offset_mapa(agent):
    lane = agent.lane
    _, lat = lane.local_coordinates(agent.position)
    return SINAL_MAPA * float(lat) / float(lane.width)


SINAL_MAPA = 1.0


def write_csv(path, rows):
    if not rows: return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        writer.writeheader();writer.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description="Agente integrado YOLOv8n + TP1 + FSM + PID no MetaDrive")
    parser.add_argument("--episodes",type=int,default=5)
    parser.add_argument("--steps",type=int,default=500)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--width",type=int,default=640)
    parser.add_argument("--height",type=int,default=360)
    parser.add_argument("--traffic-density",type=float,default=.10)
    parser.add_argument("--imgsz",type=int,default=416)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--render",dest="render",action="store_true",default=True)
    parser.add_argument("--no-render",dest="render",action="store_false")
    parser.add_argument("--record-screen",dest="record_screen",action="store_true",default=True)
    parser.add_argument("--no-screen-record",dest="record_screen",action="store_false")
    parser.add_argument("--output",default=str(Path(__file__).resolve().parent/"resultados"))
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    print("Carregando YOLOv8n e aquecendo modelo...")
    yolo=YOLOTrafficDetector(imgsz=args.imgsz,device=args.device)
    env=None
    episode_rows=[]; step_rows=[]
    screen_recorder=None; camera_writer=None
    try:
        for ep in range(args.episodes):
            print(f"\n=== EPISÓDIO {ep+1}/{args.episodes} ===")
            if env is not None:
                env.close()
            env=create_environment(args)
            obs,info=env.reset(seed=args.seed+ep)
            lane_detector=TP1LaneDetector(); fsm=DecisionFSM()
            pid_lat=PID(1.00,.015,.08,low=-1,high=1)
            pid_speed=PID(.18,.015,.01,low=-1,high=1)
            dt=float(env.config.get("decision_repeat",5))*float(env.config.get("physics_world_step_size",.02))
            lane_age=0; last_offset=0.0; mode_steps={"VISAO":0,"MAPA":0,"MRM":0}; inside_map_count=0; rejected_count=0
            pipeline_times=[]; cycle_times=[]; positions=[np.asarray(env.agent.position,dtype=float).copy()]
            collision_episode=False; collision_steps=0; previous_collision=False
            lane_inside_count=0; lane_valid_count=0; states={}
            detections_total=0; actual_steps=0
            if ep==0 and args.record_screen and args.render:
                try:
                    screen_recorder=ScreenRecorder(out/"screen_episode_01.mp4",fps=10)
                    print("Gravação de tela ativada:",out/"screen_episode_01.mp4")
                except Exception as exc:
                    print("AVISO: gravação de tela indisponível:",exc)
            if ep==0:
                camera_writer=cv2.VideoWriter(str(out/"camera_episode_01.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),10,(args.width,args.height))
            for step in range(args.steps):
                t_pipeline=time.perf_counter()
                frame=frame_from_observation(obs)
                lane=lane_detector.detect(frame)
                off_map=offset_mapa(env.agent)
                if lane["valid"] and abs(lane["offset_norm"]-off_map)>DISCORDANCIA_MAX:
                    lane={**lane,"valid":False}; rejected_count+=1
                if lane["valid"]:
                    lane_age=0; last_offset=lane["offset_norm"]; lane_valid_count+=1
                else:
                    lane_age+=1
                detections=yolo.detect(frame)
                detections_total+=len(detections)
                hazards=assess_hazards(detections,frame.shape[1],frame.shape[0])
                if lane["valid"] or lane_age<=PERDA_CURTA:
                    mode="VISAO"; lane_fsm=lane
                    measured_offset=lane["offset_norm"] if lane["valid"] else last_offset
                else:
                    mode="MRM" if lane_age>PERDA_MRM else "MAPA"
                    lane_fsm={**lane,"valid":True,"offset_norm":float(np.clip(off_map,-.6,.6))}
                    measured_offset=off_map
                    hazards={**hazards,"left_clear":False,"right_clear":False}
                mode_steps[mode]+=1
                state,target_offset,reason=fsm.update(hazards,lane_fsm,step)
                if mode=="MRM":
                    state,target_offset,reason="FREAR",0.0,"MRM: faixa perdida por mais de 5 s"
                states[state]=states.get(state,0)+1
                if state=="FREAR":
                    target_speed=0.0
                elif mode=="MAPA":
                    target_speed=V_DEGRADADO
                else:
                    target_speed=4.0 if state=="ULTRAPASSAR" else 3.5
                # No MetaDrive, a convenção de steering é invertida em relação ao sinal do offset TP1: inverter a saída corrige o desvio.
                steering=-pid_lat.update(target_offset,measured_offset,dt)
                agent=env.agent
                speed=float(getattr(agent,"speed",0.0))
                throttle=pid_speed.update(target_speed,speed,dt)
                if state=="FREAR":
                    throttle=-.85
                pipeline_s=time.perf_counter()-t_pipeline
                pipeline_times.append(pipeline_s)
                t_step=time.perf_counter()
                action=np.array([steering,throttle],dtype=np.float32)  # MetaDrive: [direção, acelerador/freio]
                obs,reward,terminated,truncated,info=env.step(action)
                sim_s=time.perf_counter()-t_step
                cycle_times.append(pipeline_s+sim_s)
                actual_steps+=1
                agent=env.agent
                pos=np.asarray(getattr(agent,"position",[0,0]),dtype=float).copy()
                positions.append(pos)
                flags=collision_flags(info,agent)
                collided=any(flags.values())
                if collided and not previous_collision:
                    collision_steps+=1
                collision_episode=collision_episode or collided
                previous_collision=collided
                within=bool(lane["valid"] and abs(lane["offset_norm"])<=.45)
                lane_inside_count+=int(within)
                off_map_pos=offset_mapa(agent)
                inside_map_count+=int(abs(off_map_pos)<=.45)
                annotated=yolo.annotate(lane["overlay"] if lane["valid"] else frame,detections)
                color=(0,200,0) if state=="SEGUIR_FAIXA" else ((0,165,255) if state=="ULTRAPASSAR" else (0,0,255))
                cv2.putText(annotated,f"{state} [{mode}] | offset={measured_offset:+.3f} | steer={steering:+.2f} | thr={throttle:+.2f}",
                            (8,22),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
                cv2.putText(annotated,f"lane_valid={lane['valid']} | detections={len(detections)} | collision={collided}",
                            (8,43),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
                if ep==0 and camera_writer is not None:
                    camera_writer.write(annotated)
                if args.render:
                    cv2.imshow("Ex4a - camera: YOLO + faixas + FSM", annotated); cv2.waitKey(1)
                if args.render:
                    try: env.render()
                    except Exception: pass
                if screen_recorder is not None:
                    screen_recorder.write()
                step_rows.append({
                    "episode":ep+1,"step":step+1,"state":state,"reason":reason,
                    "mode":mode,"lane_valid":int(lane["valid"]),"lane_offset_norm":measured_offset,
                    "offset_mapa":off_map,
                    "within_lane_proxy":int(within),"detections":len(detections),
                    "persons":hazards["person_count"],"vehicles":hazards["vehicle_count"],
                    "steering":steering,"throttle_brake":throttle,"speed_mps":speed,
                    "reward":float(reward),"pipeline_ms":pipeline_s*1000,
                    "closed_loop_ms":(pipeline_s+sim_s)*1000,"collision":int(collided)
                })
                if args.render:
                    try: env.render()
                    except Exception: pass
                if (step+1)%100==0:
                    print(f"step {step+1}/{args.steps} | estado={state} | modo={mode} | offset={measured_offset:+.3f} | FPS pipeline={1/np.mean(pipeline_times):.2f}")
                if (terminated or truncated) and step<args.steps-1:
                    print("AVISO: episódio terminou antes dos 500 steps; verificar condição terminal/configuração.")
                    break
            if positions:
                distance=sum(float(np.linalg.norm(positions[i]-positions[i-1])) for i in range(1,len(positions)))
            else:
                distance=0.0
            fps_pipeline=float(1/np.mean(pipeline_times)) if pipeline_times else 0.0
            fps_closed=float(1/np.mean(cycle_times)) if cycle_times else 0.0
            lane_pct=100.0*lane_inside_count/max(1,actual_steps)
            row={
                "episode":ep+1,"steps_executed":actual_steps,"fps_pipeline_mean":round(fps_pipeline,3),
                "fps_closed_loop_mean":round(fps_closed,3),"collision":int(collision_episode),
                "collision_events_proxy":collision_steps,"collision_rate_pct_episode":100.0*int(collision_episode),
                "distance_m":round(distance,3),"lane_time_pct":round(lane_pct,2),
                "lane_valid_pct":round(100*lane_valid_count/max(1,actual_steps),2),
                "lane_rejected_pct":round(100*rejected_count/max(1,actual_steps),2),
                "lane_time_pct_mapa":round(100*inside_map_count/max(1,actual_steps),2),
                "mode_steps":json.dumps(mode_steps),
                "mean_yolo_detections_per_step":round(detections_total/max(1,actual_steps),3),
                "state_steps":json.dumps(states,ensure_ascii=False)
            }
            episode_rows.append(row)
            print("Resumo episódio:",row)
            write_csv(out/"episodios_metricas.csv",episode_rows)
            write_csv(out/"steps_metricas.csv",step_rows)
            if ep==0 and camera_writer is not None:
                camera_writer.release();camera_writer=None
            if screen_recorder is not None:
                screen_recorder.close();screen_recorder=None
        write_csv(out/"episodios_metricas.csv",episode_rows)
        write_csv(out/"steps_metricas.csv",step_rows)
        aggregate={
            "episodes":len(episode_rows),
            "steps_requested_per_episode":args.steps,
            "fps_pipeline_mean":round(float(np.mean([r["fps_pipeline_mean"] for r in episode_rows])),3),
            "collision_rate_pct":round(100*float(np.mean([r["collision"] for r in episode_rows])),2),
            "distance_mean_m":round(float(np.mean([r["distance_m"] for r in episode_rows])),3),
            "lane_time_mean_pct":round(float(np.mean([r["lane_time_pct"] for r in episode_rows])),2),
            "fps_closed_loop_mean":round(float(np.mean([r["fps_closed_loop_mean"] for r in episode_rows])),3)
        }
        (out/"resumo_agregado.json").write_text(json.dumps(aggregate,indent=2,ensure_ascii=False),encoding="utf-8")
        table="| Episódio | FPS pipeline | Colisão | Distância (m) | Tempo dentro da faixa (%) |\n|---:|---:|---:|---:|---:|\n"
        for r in episode_rows:
            table+=f'| {r["episode"]} | {r["fps_pipeline_mean"]:.2f} | {r["collision"]} | {r["distance_m"]:.2f} | {r["lane_time_pct"]:.2f} |\n'
        table+="\nMédia: **{fps_pipeline_mean:.2f} FPS**, **{collision_rate_pct:.1f}%** dos episódios com colisão, **{distance_mean_m:.2f} m** e **{lane_time_mean_pct:.2f}%** do tempo dentro da faixa (proxy visual).".format(**aggregate)
        (out/"tabela_final.md").write_text(table,encoding="utf-8")
        print("\nRESULTADO AGREGADO:",json.dumps(aggregate,indent=2,ensure_ascii=False))
        print("Arquivos gerados em:",out.resolve())
        if args.record_screen and args.render and not (out/"screen_episode_01.mp4").exists():
            print("ATENÇÃO: vídeo de tela não foi criado. Execute em desktop com MetaDrive visível.")
    finally:
        if camera_writer is not None: camera_writer.release()
        if screen_recorder is not None: screen_recorder.close()
        if env is not None: env.close()
        if args.render:
            cv2.destroyAllWindows()

if __name__=="__main__":
    main()

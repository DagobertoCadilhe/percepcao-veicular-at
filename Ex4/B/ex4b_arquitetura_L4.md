# Arquitetura de um veículo autônomo SAE L4 para campus universitário

**Autor:** Dagoberto do Nascimento Cadilhe
**Disciplinas:** DR2 (Visão Computacional) e DR4 (Veículos Autônomos e Robótica Móvel), INFNET
**Data:** Dezembro/2026

## 0. Escopo e ODD

O veículo proposto é um *shuttle* elétrico de 8 lugares que circula pelas vias internas de um campus universitário. Ele é SAE L4: dentro do seu domínio operacional (ODD), o sistema executa toda a tarefa de direção (DDT) e também o *fallback*, sem motorista de prontidão. Fora do ODD, o veículo não parte ou executa uma manobra de risco mínimo (MRM) e para em local seguro.

O ODD segue o exemplo `01_odd_sae_l4_campus.py` do professor:

- **Vias:** internas, pavimentadas e previamente mapeadas, com geofence ativa.
- **Velocidade:** até 15 km/h.
- **Clima:** seco ou chuva leve validada em ensaio.
- **Exclusões:** alagamento, neblina densa e obras não mapeadas.

A baixa velocidade é a decisão de projeto mais importante. A 15 km/h (4,2 m/s), a distância de frenagem com 3 m/s² e 0,2 s de atraso é cerca de 3,8 m (exemplo `22_ttc_distancia_frenagem.py`). Isso permite sensores de alcance moderado e um orçamento de latência confortável.

## 1. Especificação de sensores

| Sensor | Qtd. | Posição | Função | Custo estimado (R$) |
|---|---:|---|---|---:|
| Câmera RGB 2 MP, HDR, 60° | 2 | Para-brisa (par estéreo, base 30 cm) | Faixas, semáforos, placas, YOLO | 2 × 2.500 |
| Câmera olho-de-peixe 190° | 4 | Frente, traseira e retrovisores | Visão 360° (surround view) e manobras | 4 × 1.200 |
| LiDAR 16 canais (classe VLP-16), 100 m | 1 | Teto, centro | Localização por ICP/NDT, obstáculos 3D | 25.000 |
| LiDAR 2D de segurança, 25 m | 2 | Para-choques dianteiro e traseiro | Pedestre muito próximo e parada de segurança | 2 × 6.000 |
| Radar 77 GHz | 1 | Grade frontal | Distância e velocidade relativa com chuva | 4.000 |
| IMU 6 eixos (MEMS, grau automotivo) | 1 | Centro de massa | Predição do EKF, inclinação | 3.000 |
| GNSS RTK com duas antenas | 1 | Teto | Pose global nas áreas abertas | 9.000 |
| Encoders de roda | 4 | Rodas | Odometria | 1.000 |
| **Total aproximado** | | | | **≈ 74.000** |

As câmeras são a fonte mais rica e barata de semântica. No TP1, porém, o CLAHE mostrou que quadrantes da mesma imagem variaram de 45 a 119 de brilho médio, e no TP2 o Canny caiu de F1 0,85 para ≈0,69 com sombra simulada. Por isso a câmera não pode ser o único sensor de obstáculos.

O LiDAR mede geometria independentemente da iluminação, e é a base da localização sob marquises e estacionamentos cobertos, onde o GNSS degrada. O radar mede velocidade relativa diretamente e funciona com chuva. O GNSS RTK corrige o drift do SLAM em áreas abertas. Os LiDARs 2D de para-choque formam uma camada de segurança simples, certificável e independente da rede neural.

## 2. Diagrama de blocos da arquitetura de software

```mermaid
flowchart LR
  subgraph S[Sensores]
    CAM[Câmeras] ; LID[LiDAR 3D/2D] ; RAD[Radar] ; IMU[IMU + encoders] ; GNSS[GNSS RTK]
  end
  subgraph P[Percepção]
    LANE[Faixas TP1: BEV + HLS/Sobel]
    DET[YOLOv8n + segmentação]
    FLOW[Fluxo óptico / tracking]
    FUS[Fusão de objetos + TTC]
  end
  subgraph L[Localização]
    ICP[ICP / NDT no mapa]
    EKF[EKF: IMU + odometria + GNSS + ICP]
  end
  subgraph G[Planejamento global]
    ASTAR[A* no grafo de vias do campus]
  end
  subgraph LP[Planejamento local]
    FSM[FSM comportamental]
    SPL[Spline cúbica + checagem de lacuna]
  end
  subgraph C[Controle]
    PIDL[PID lateral anti-windup]
    PIDV[PID longitudinal]
  end
  SUP[Supervisor de segurança / MRM]
  CAM --> LANE & DET & FLOW
  LID --> ICP & FUS
  RAD --> FUS
  DET & FLOW --> FUS
  IMU & GNSS --> EKF
  ICP --> EKF
  EKF --> ASTAR --> FSM
  LANE & FUS --> FSM --> SPL --> PIDL
  FSM --> PIDV
  PIDL & PIDV --> ATU[Direção / tração / freio]
  SUP -. monitora .-> P & L & LP & C
  SUP -. MRM .-> PIDV
```

O fluxo segue a arquitetura modular do Ex1b deste AT (percepção → planejamento → execução), acrescida dos módulos de localização e planejamento global e de um supervisor de segurança. O supervisor recebe a validade e a "idade" de cada saída (exemplo `24_fusao_percepcao_yolo_faixa.py`) e pode forçar a MRM.

## 3. Técnicas escolhidas por módulo (com dados reais deste AT)

Todas as técnicas abaixo foram implementadas e medidas por mim nos exercícios deste AT (DR4).

| Módulo | Técnica escolhida | Onde fiz e o que medi | Para que serve no ônibus | Alternativa descartada e motivo |
|---|---|---|---|---|
| Decisão | Máquina de estados (FSM) com TTC | Ex1A: freou quando o TTC chegou a 1,8 s; 0 colisões em L2 e L3 | Decisões previsíveis e fáceis de auditar | Política de RL ponta a ponta: não auditável para certificação |
| Controle | PID lateral e de velocidade | Ex1A e Ex1B: manteve faixa e distância sem colisões | Volante e velocidade com custo de CPU desprezível | MPC: melhor em curvas, porém exige modelo e mais CPU |
| Detecção de objetos | YOLOv8n | Ex1B: 18,0 ms por imagem (57% do pipeline de 31,8 ms, ~31 FPS) | Achar carros e pedestres | Só LiDAR: não diz o que é o objeto |
| Aproximação | Fluxo óptico (Lucas-Kanade) | Ex1B: 0,3 ms por imagem | Saber se algo está se aproximando (TTC visual) | Rodar o YOLO mais vezes: custo 60× maior |
| Odometria | ICP sobre o LiDAR | Ex2A: drift de 3,7 m em 45 m (8,2%) | Estimar o movimento do ônibus | Só encoders de roda: escorregam e acumulam erro |
| Localização | EKF-SLAM com cantos como landmarks | Ex2B: erro final de 3,7 m → 0,2 m (−94,5%) | Corrigir o drift com pontos fixos do campus | Só ICP: drift sem limite |
| Aprendizado (apoio) | PPO e Behavioral Cloning | Ex3A e Ex3B: PPO com 0% de colisões contra 15% do DQN; BC aprende em 0,4 s; fine-tuning BC → PPO sem ganho (27,76) | Testes e cenários raros em simulação | Política aprendida no carro real: frágil fora do que viu no treino |
| Degradação graciosa | Plano B: seguir o mapa quando a câmera perde a faixa | Ex4A: distância média de 111 m → 157 m; o carro deixou de travar | Não parar no meio da via quando a câmera falha | Parar sempre que a faixa some: trava o veículo |

As técnicas clássicas (FSM, PID, EKF) ficam no caminho crítico porque são determinísticas, rápidas e auditáveis. As redes neurais (YOLO) entram onde não há alternativa clássica e sempre redundadas por LiDAR e radar. O Ex3 mostrou que uma política aprendida não superou o perito por regras nesse cenário, e por isso ela fica só como apoio em simulação, não no controle do L4.

## 4. Requisitos de hardware embarcado

| Item | Especificação | Justificativa |
|---|---|---|
| Computador principal | NVIDIA Jetson AGX Orin 64 GB (275 TOPS, 15–60 W) | YOLO com TensorRT INT8 em < 10 ms; segmentação e ICP em GPU |
| Computador de segurança | MCU ASIL-D (ex.: Infineon AURIX) | Supervisor, LiDAR 2D de para-choque, freio de emergência, watchdog |
| Rede | Ethernet automotiva 1 Gbit/s + CAN FD para atuadores | CAN FD dá 64 bytes por quadro e taxa maior que o CAN 2.0A (TP1) |
| Consumo | ≈ 120 W para computação e sensores | Menos de 3% de uma bateria de tração de 10 kWh por hora |
| Latência máxima | 100 ms do sensor ao atuador (≥ 10 Hz) | A 4,2 m/s, o veículo anda 0,42 m nesse intervalo, menos que a margem de 1 m dos LiDARs 2D |

No Ex1b (3 episódios de 300 steps, no meu PC), o pipeline completo levou ≈32 ms por step (~31 FPS), com o YOLO como gargalo (18,0 ms, 57%) e o detector de faixas logo atrás (13,2 ms, 42%). Isso já cabe com folga no orçamento de 100 ms. Com TensorRT INT8 no Orin, o YOLO deve cair para menos de 10 ms, sobrando margem para segmentação semântica e fusão. O supervisor fica em hardware separado para continuar atuando se o computador principal travar.

## 5. Cenários críticos de falha e degradação graciosa

1. **Câmera ofuscada (sol baixo) ou suja.** A detecção de faixas fica inválida, sinal medido no Ex4A pelo indicador `lane_valid` (que também descarta leituras da câmera que discordam do mapa).
   - Até 0,3 s de perda, o controle mantém a última referência.
   - Depois disso, o veículo segue a trajetória do mapa localizado por LiDAR, limitado a 7 km/h e sem ultrapassagens.
   - Se a perda passar de 5 s, a MRM é acionada e o veículo para no acostamento. Esta lógica segue o exemplo `29_falha_percepcao_degradacao.py`.
   - Essa estratégia foi implementada e testada no Ex4A deste AT: sem ela, o carro travava parado sempre que perdia a faixa numa curva ou cruzamento; com ela, a distância média por episódio subiu de 111 m para 157 m.

2. **Perda de localização** (GNSS bloqueado e ICP divergente num estacionamento coberto e repetitivo). O supervisor detecta a falha quando a covariância do EKF passa de 0,5 m ou quando o erro médio do ICP sobe.
   - O EKF continua com IMU e odometria de roda, que segura por poucos segundos (no Ex2A, o ICP puro acumulou 3,7 m em 45 m).
   - O veículo reduz a velocidade e procura landmarks conhecidos.
   - Se não recuperar a integridade em 10 s, executa a MRM.

3. **Falha do computador principal** (travamento, superaquecimento ou watchdog). O MCU de segurança deixa de receber o heartbeat em 50 ms e assume sozinho: aplica frenagem controlada de 2 m/s² até parar, liga o pisca-alerta e notifica a central. O LiDAR 2D de para-choque continua ativo nesse modo e garante a parada diante de um pedestre.

Em todos os casos, o princípio é reduzir capacidade antes de reduzir segurança: primeiro proibir manobras, depois limitar a velocidade e, por fim, parar.

## 6. Roadmap em 4 fases

| Fase | Duração | Entregas | Milestone mensurável |
|---|---|---|---|
| 1. Simulação | 3 meses | Stack completo no MetaDrive/CARLA com mapa do campus; agente do Ex4A + localização do Ex2 | 1000 episódios com 0 colisões; ≥ 95% do tempo dentro da faixa; latência p95 < 100 ms |
| 2. Veículo instrumentado com motorista | 3 meses | Sensores calibrados; gravação de 200 h de dados; percepção em modo sombra | YOLO com mAP ≥ 0,6 nas classes do campus; erro de localização < 0,2 m em 95% do trajeto |
| 3. Piloto fechado com operador de segurança | 4 meses | Operação a 10 km/h em rota fixa fora do horário de aula | ≥ 500 km com < 1 intervenção por 50 km; todas as MRM testadas por injeção de falha |
| 4. Operação L4 no ODD | 6 meses | Operação sem operador a bordo, com monitoramento remoto | ≥ 5000 km sem intervenção de segurança; disponibilidade ≥ 98%; relatório de safety case aprovado |

Cada fase só começa quando todos os milestones da anterior forem atingidos. Os dados reais coletados na fase 2 substituem as cenas sintéticas usadas em DR2 e DR4, principal limitação de todos os experimentos destas disciplinas.

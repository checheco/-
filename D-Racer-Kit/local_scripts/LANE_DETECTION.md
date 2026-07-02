# 차선검출 오프라인 실험 설계 문서 (lane_preview.py)

> **위치/성격**: `D-Racer-Kit/local_scripts/` (git-ignore). 로컬 전용 실험 도구이며 차량/배포 코드가 아님.
> **목적**: 녹화 클립으로 여러 검출 로직을 **모드 선택 + 파라미터 튜닝**만으로 비교하고, 대회 당일 실제 트랙에서 최적 조합을 고른다.
> **비목표**: 이 문서/코드는 조향·throttle 등 차량 제어를 직접 수행하지 않는다(검출·상태추정까지만, 제어는 분리).

관련 문서: 대회 규정 요약은 `Notice/미션 및 규정 설명 OT.pdf`, 카메라/토픽은 [D-Racer-Kit/docs/](../docs/) 참고.

---

## 1. 설계 원칙

1. **config-driven 합성 파이프라인** — 각 축(A~F)을 조합 가능한 단계로 두고, "모드"는 `Cfg` 프리셋일 뿐이다. 로직 중복·경우의 수 폭발을 막는다.
2. **한 축에서 다기능 조합 허용** — segmentation을 `HSV OR LAB`, `(HSV OR LAB) AND edge`처럼 결합한다.
3. **BEV/IPM은 optional·저우선** — 4점 호모그래피 캘리브레이션 부담 + 카메라 각도 미확정. 이미지 공간에서 안정화 후 필요 시에만.
4. **ROI 형태/점유도를 적극 실험** — BEV 대신 하단 크롭 + 사다리꼴 ROI를 다양하게 스윕.
5. **검출 ↔ 제어 분리** — 이 도구의 출력은 `center_error / heading_error / confidence / state`까지. 제어 매핑은 별도.

### 파이프라인 흐름
```
프레임(BGR)
  └─ A. segmentation ─ B. ROI ─ C. extraction ─ D. state ─┬─ E. temporal ─ F. failsafe(주석)
                                                          └─ 시각화(side-by-side 패널)
```

---

## 2. 조합(fusion) 방식 분류

| 방식 | 의미 | 용도 | 코드상 |
|---|---|---|---|
| OR fusion | 하나라도 검출되면 후보 | recall 확보 | `fuse='or'` (HSV\|LAB) |
| AND fusion | 둘 다 만족 | FP 제거 | `fuse='and'` |
| cascade | 앞 결과를 뒤가 정제 | FP 제거(과소검출 방지) | `edge_validate=True` (edge dilate 후 AND) |
| fallback | 1순위 실패 시 2순위 | 실패 대응 | (M6 예정) HSV→Adaptive |
| weighted | 가중 합 | 미사용 | — |

> **주의(구현 보정)**: 채운 흰마스크와 얇은 Canny를 raw 픽셀 AND하면 과도하게 얇아진다. 그래서 **에지를 dilate 후 AND**하는 cascade로 구현(`edge_dilate`).

---

## 3. 축별 설계

각 파라미터는 `Cfg` 데이터클래스 필드명 / 기본값 기준.

### 축 A — 차선 픽셀 분리 (segmentation)
| 후보 | 구성 | 목적 | 상태 |
|---|---|---|---|
| A1 | HSV white | 기본 흰색 분리 | ✅ `use_hsv` |
| A2 | LAB L-channel | 밝기 보조 | ✅ `use_lab` |
| A3 | HSV OR LAB | recall↑ | ✅ (M2) |
| A5 | (HSV OR LAB) AND edge(cascade) | FP↓ | ✅ `edge_validate` (M3) |
| A6 | Adaptive threshold | 조명 편차 | ⬜ (M6 예정) |
| A7 | HSV fallback Adaptive | 실패 대응 | ⬜ (M6 예정) |
| A8 | HSV+LAB+morphology | 안정 mask | ✅ `morph_kernel` 항상 적용 |

**파라미터**: `hsv_s_max=80`(흰색=저채도), `hsv_v_min=160`(고명도), `lab_l_min=170`, `canny_lo=50`, `canny_hi=150`, `edge_dilate=2`, `morph_kernel=3`(점선 틈 메움, MORPH_CLOSE).

### 축 B — ROI / 기하
| 후보 | 구성 | 상태 |
|---|---|---|
| B1 | 고정 하단 ROI | ✅ `roi_top_frac` |
| B2 | 사다리꼴 ROI | ✅ `trap_top_w`/`trap_bot_w` |
| B3 | horizon cut | ✅ (roi_top_frac로 상단 컷) |
| B4 | 이전 프레임 기반 동적 ROI | ⬜ 후속 |
| B5 | 하단 + 사다리꼴 (기본값) | ✅ 기본 |
| B7 | BEV/IPM | ⬜ optional, 저우선 |

**파라미터**: `roi_top_frac=0.55`(상단 55% 무시), `trap_top_w=0.55`, `trap_bot_w=1.0`. CLI `--roi-top`으로 즉시 스윕.

### 축 C — 차선 포인트/모델 추출
| 후보 | 구성 | 상태 |
|---|---|---|
| C1 | row centroid | ✅ 행별 좌/우 흰선 → 중심 |
| C2 | scanline 좌/우 분리 | ✅ (중심 기준 좌/우 split) |
| C3 | contour filtering | ✅ `min_contour_area` |
| C6 | polynomial fit(2차) | ✅ `do_polyfit` (`--polyfit`) |
| C5 | HoughLinesP heading | ⬜ (M4 예정) |
| C4 | connected components | ⬜ (contour로 대체) |

**로직**: 각 행에서 중심(cx) 기준 좌측 최댓값·우측 최솟값을 차선 경계로, 중심=중점. 한쪽만 보이면 `lane_width_default=0.6·W`(또는 직전 추정폭 `lane_width_est`)로 보정(D4 fallback 내장).

### 축 D — LaneState 추정
| 출력 | 정의 | 상태 |
|---|---|---|
| center_error | 하단부 중심 x의 평균을 [-1,1] 정규화 | ✅ |
| heading_error | 중심점 선형 fit 기울기 → 각도 | ⚠️ 산식 거칠음(재정의 필요) |
| confidence | 유효 행 수 / 전체 스캔 행 수 | ✅ |
| curvature | 2차 피팅 곡률 | ⬜ (M5 예정) |
| lane_width_est | 직전 유효 차선폭 | ✅ (fallback용) |
- 추천 기본 출력 = **D7: center + heading + confidence**.

### 축 E — 시간적 안정화
| 후보 | 상태 | 파라미터 |
|---|---|---|
| E1 EMA | ✅ | `ema_alpha=0.4` |
| E4 outlier rejection | ✅ | `outlier_jump=0.5` (|Δcenter_error| 초과 시 기각) |
| E3 previous valid hold | ✅ | 손실 시 직전 EMA 유지 |
| E2 median | ⬜ (M5 예정) |
| E8 Kalman | ✖ 과함 |
- 추천 기본 = **E6: outlier reject + EMA** (+ prev-hold).

### 축 F — fallback / fail-safe (오프라인은 주석만)
| state 표기 | 조건 | 차량 의미(추후) |
|---|---|---|
| `OK` | conf 충분 | 정상 주행 |
| `LOW_CONF(slow)` | conf < `conf_low`*1.6 | 감속 |
| `OUTLIER(reject)` | center 급변 | 직전값 유지 |
| `HOLD(prev)` | 검출 실패, lost < N | 직전 조향 유지 |
| `LOST(stop)` | lost ≥ `lost_stop_frames` | 정지 |
- 파라미터: `conf_low=0.25`, `lost_stop_frames=8`.
- 추천 기본 = **F7: confidence 감속 + prev hold + N프레임 lost stop**.

---

## 4. 실험군(프리셋) 구성

| 모드 | Segmentation | Geometry | Extraction | Filtering | 목적 | 우선순위 | 상태 |
|---|---|---|---|---|---|---|---|
| **M1 Basic** | HSV | 하단+사다리꼴 | contour+centroid | EMA | 베이스라인 | 1 | ✅ |
| **M2 Brightness** | HSV OR LAB | 하단+사다리꼴 | contour+centroid | EMA | 흰선 recall↑ | 1 | ✅ |
| **M3 Strict** | (HSV OR LAB) AND edge | 하단+사다리꼴 | contour+centroid | EMA | FP 억제 | 1 | ✅ |
| M4 Heading | HSV OR LAB | 하단+사다리꼴 | centroid+Hough heading | outlier+EMA | 방향 안정화 | 2 | ⬜ |
| M5 Curve | HSV OR LAB | 하단+사다리꼴 | contour+centroid+polyfit | median+EMA | 곡선 대응 | 2 | ⬜ |
| M6 Fallback | HSV → Adaptive | 하단+사다리꼴 | contour+centroid | hold+EMA | 조명 변화 | 3 | ⬜ |
| M7 Optional BEV | HSV | BEV/IPM | sliding window+polyfit | EMA | 정밀(옵션) | optional | ⬜ |

---

## 5. 실험 절차

```
Step 1  M1로 전체 클립 debug 결과 확인 (베이스라인)
Step 2  M2 vs M3 비교 — M2가 더 잘 잡는가 / M3가 오검출을 줄이는가
Step 3  M4로 heading_error 안정성 확인
Step 4  M5로 곡선 구간 center_error jitter 감소 확인
Step 5  M6 fallback이 실제로 필요한지 판단
Step 6  이미지 공간이 한계일 때만 M7(BEV) 실험
```

**ROI 스윕**: 각 모드에서 `--roi-top`을 0.5 / 0.55 / 0.6 / 0.65로 바꿔 배경 오검출 vs 원거리 차선 확보의 균형을 본다.

---

## 6. 사용법

```bash
# 로컬 venv 사용 (레포 루트의 .venv)
cd D-Racer-Kit/local_scripts
CLIP="../bagfile/test track 주행예시 클립(1).mp4"

# 단일 모드
../../.venv/bin/python lane_preview.py "$CLIP" --mode M2

# 모드 비교 일괄
for m in M1 M2 M3; do ../../.venv/bin/python lane_preview.py "$CLIP" --mode $m; done

# ROI 스윕 + 곡선 피팅 오버레이
../../.venv/bin/python lane_preview.py "$CLIP" --mode M2 --roi-top 0.65 --polyfit
```

**CLI 인자**: `input`(mp4), `--mode {M1,M2,M3}`, `--roi-top FLOAT`, `--polyfit`, `--output PATH`.
**출력**: `<클립명>__<모드>.mp4` (side-by-side 패널, git-ignore).

### 패널 해석
```
[ 원본 + ROI(노란 사다리꼴) + 중앙선 | 마스크(분리&ROI) | 검출: 초록점=행중심, 자홍선=2차피팅, 빨강선=EMA중심, 좌상단 상태텍스트 ]
```
- `center_err`: 차선중심의 횡오차([-1,1], +우측). `ema`: 평활값. `heading`: 각도(재정의 예정). `confidence`: 유효행 비율. `state`: F축 상태.

---

## 7. 알려진 한계 / TODO

- [ ] **heading_error 산식 재정의** (수직 기준각). 현재 값이 과도.
- [ ] contour **종횡비/길이 필터** 추가 → 원거리 물체 덩어리 제거(현재 area만).
- [ ] M4(Hough heading) / M5(polyfit+median+curvature) / M6(Adaptive fallback) 구현.
- [ ] 동적 ROI(B4/B6): 이전 차선 주변만 탐색.
- [ ] 좌/우 차선 개별 신뢰도 및 lane_width 이상치 처리.
- [ ] (선택) M7 BEV: 카메라 각도 확정 후 4점 캘리브레이션.
- [ ] 검출 확정 후 → 제어 매핑(P/PID)·시간적 확인은 **별도 노드/문서**로.

## 8. 대회장 운용 메모

- 이 구조의 목표: 현장에서 **알고리즘을 새로 짜지 않고**, `--mode` 선택 + threshold/ROI/필터 파라미터 튜닝만으로 대응.
- 실제 트랙은 조명·차선색·곡률·배경·카메라 각도가 이 클립과 다르므로, 위 실험 절차로 후보를 좁혀 두고 당일 최종 선택.
- 확정 로직만 온보드 `opencv_node`(또는 신규 `lane_detect` 노드)로 이식하여 D3-G에서 지연/FPS 검증.

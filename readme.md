# DRAM 적층 구조 최적화 시스템

웨이퍼 결함 데이터를 분석하여 DRAM 3D 적층 구조에 최적화된 8개 단위 그룹을 생성하는 시스템입니다.

## 파일 구조

- **`check.py`**: PKL 파일 무결성 검사 스크립트
- **`code1.py`**: 메인 그룹화 알고리즘 (머신)
- **`export_to_excel.py`**: `grouped.txt`를 엑셀 파일로 변환

## 설정

사용자가 변경해야 하는 변수:
- **`pkl_path`**: 각 파일에서 사용할 PKL 파일 경로

## 알고리즘 상세

### 1. check.py - 데이터 무결성 검사

**목적**: PKL 파일의 데이터 구조와 품질을 검증

**알고리즘**:
1. PKL 파일 로드 및 기본 정보 출력 (shape, columns, dtypes)
2. 결측치 개수 확인
3. failureType 분포 분석 (리스트/중첩 형태 처리)
4. waferMap/tsv_matrix 형태 검증

**출력**:
- 데이터셋 기본 통계
- failureType 분포
- 데이터 타입 및 구조 정보

---

### 2. code1.py - 메인 그룹화 알고리즘

**목적**: 웨이퍼 결함 데이터를 DRAM 적층 구조에 최적화된 8개 단위 그룹으로 분류

#### 2.1 데이터 전처리

**알고리즘**:
1. PKL 파일 로드
2. failureType 정규화 (리스트 → 문자열 변환)
3. 타겟 라벨 필터링: `['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Near-full', 'Random', 'Scratch', 'None']`

#### 2.2 Feature Extraction (ResNet18 기반)

**알고리즘**:
1. **WaferDataset 클래스**:
   - `tsv_matrix` (32×32) → 64×64로 리사이즈
   - 정규화: 값 / 2.0
   - PyTorch Tensor 변환

2. **ResNet18 Feature Extractor**:
   - 사전 학습된 `wafer_classifier.pth` 모델 로드
   - 마지막 FC 레이어 제거하여 feature 추출
   - 배치 단위로 feature 추출 (batch_size=64)

**출력**: 각 웨이퍼에 대한 고차원 feature vector

#### 2.3 KMeans Clustering

**알고리즘**:
1. 사전 학습된 `kmeans_model.pkl` 로드
2. 추출된 feature에 대해 클러스터 예측
3. 클러스터 → failureType 패턴 매핑:
   ```python
   cluster_to_pattern = {
       0: "Donut", 1: "Center", 2: "Random",
       3: "Edge-Ring", 4: "Scratch", 5: "Donut",
       6: "Loc", 7: "Random", 8: "Edge-Loc"
   }
   ```

#### 2.4 Cost Matrix 계산

**목적**: 모든 웨이퍼 쌍 간의 적층 비용 계산

**Cost Function**:
```
cost(i, j) = λ₁ × spatial_overlap + λ₂ × type_penalty + λ₃ × critical_overlap
```
여기서 λ₁=0.35, λ₂=0.45, λ₃=0.20 (합=1.0)

**구성 요소**:

1. **spatial_overlap(mask_i, mask_j)**:
   - 두 마스크의 공간적 겹침 비율
   - `overlap / (sum(mask_i) + sum(mask_j))`

2. **type_penalty(t1, t2)**:
   - failureType 조합에 따른 페널티
   - `forbidden_pairs`에 포함되면 `inf` 반환
   - 그 외는 `base_type_penalty` 테이블 참조 (기본값: 0.2)

3. **critical_overlap(mask_i, mask_j)**:
   - 중심부 가중치 맵(W_critical)을 적용한 겹침
   - 중심부일수록 높은 가중치 (center_weight=2.0)
   - `sum(W_critical × mask_i × mask_j)`

**알고리즘**:
- 모든 쌍 (i, j)에 대해 cost 계산 (O(N²))
- 4% 진행률마다 터미널 출력 (진행률, 경과 시간, ETA)
- 대칭 행렬: `cost_mat[i, j] = cost_mat[j, i]`

#### 2.5 그리디 그룹화 알고리즘

**목적**: 8개 단위 그룹 생성 (같은 failureType 중복 방지)

**핵심 제약 조건**:
- **같은 failureType 금지**: 각 그룹에 서로 다른 failureType만 포함
- **무조건 8개**: 부분 그룹 불허

**알고리즘**:

1. **`_pick_next(group, remaining)` 함수**:
   ```
   입력: 현재 그룹, 남은 후보 리스트
   출력: 다음에 추가할 최적 후보 인덱스
   
   알고리즘:
   1. 현재 그룹의 failureType 집합 생성
   2. remaining의 각 후보 j에 대해:
      - candidate_type이 group_types에 있으면 제외 (같은 타입 필터링)
      - 그룹 내 평균 비용 계산: mean(cost_mat[j, g] for g in group)
      - 최소 비용 후보 선택
   3. 최적 후보 반환 (없으면 None)
   ```

2. **메인 그룹화 루프**:
   ```
   remaining = [0, 1, 2, ..., N-1]
   groups = []
   max_attempts = len(remaining) * 2
   
   while len(remaining) >= 8 and attempt_count < max_attempts:
       seed = remaining.pop(0)
       group = [seed]
       
       for 7번 반복:
           pick = _pick_next(group, remaining)
           if pick is None:
               failed = True
               break
           remaining.remove(pick)
           group.append(pick)
       
       if failed:
           # 실패 시 seed와 추가된 요소들을 remaining에 다시 추가
           remaining.append(seed)
           for item in group[1:]:
               remaining.append(item)
           continue  # 다음 시도
       
       groups.append(group)  # 성공적으로 8개 그룹 생성
   ```

**특징**:
- 실패한 그룹의 seed 재사용으로 데이터 활용률 극대화
- 무한 루프 방지: 최대 시도 횟수 제한
- 100개 그룹마다 진행 상황 출력

#### 2.6 결과 저장

**출력 파일**: `grouped.txt`
- NumPy array 형식으로 저장
- 모든 그룹 데이터 포함 (생략 없음)
- shape 정보 및 생성 시간 포함

**시각화**:
- NetworkX를 이용한 그룹 그래프 시각화
- 그룹 구성 표시 (Plot2)

---

### 3. export_to_excel.py - 엑셀 변환

**목적**: `grouped.txt` 파일을 엑셀로 변환하여 분석 용이성 제공

**알고리즘**:

1. **파일 파싱**:
   - `grouped.txt`에서 shape 정보 추출
   - 각 그룹의 인덱스 배열 파싱

2. **데이터 매핑**:
   - 각 그룹의 인덱스를 원본 PKL 데이터와 매핑
   - 그룹번호, 그룹내위치, 데이터인덱스 추출
   - 원본 데이터 필드 추가: `chip_uid`, `lotName`, `failureType`, `dieSize`, `trainTestLabel`, `die_status`

3. **엑셀 스타일링**:
   - 헤더: 파란색 배경, 흰색 글씨, 중앙 정렬
   - 그룹별 교대 색상 구분 (연한 파란색/연한 주황색)
   - 컬럼 너비 자동 조정

**출력 파일**: `grouped_data.xlsx`

---

## 물리적 제약 조건

### DRAM 적층 구조 이론

1. **같은 failureType 금지**:
   - 같은 타입이 같은 위치에 적층되면 물리적 불량 누적
   - 예: Donut 2개 적층 → 모든 층에서 같은 위치에 환형 결함 → 불량 DRAM 생성

2. **다이버시티 원칙**:
   - 서로 다른 failureType 조합으로 리스크 분산
   - 한 층의 결함을 다른 층의 정상 영역으로 보완 가능

3. **TSV 적층 구조**:
   - 중심부는 TSV 밀도가 높아 같은 결함의 영향이 큼
   - `critical_overlap`에서 중심부 가중치 적용 (center_weight=2.0)

### base_type_penalty 가중치

**위험도 기반 페널티**:
- 높은 위험 (0.5~0.7): 중심부 관련 조합 (Center, Donut)
- 중간 위험 (0.3~0.5): 가장자리 관련 조합 (Edge-Ring, Loc)
- 낮은 위험 (0.15~0.3): 랜덤/스크래치 조합

**forbidden_pairs**: 같은 타입 조합은 `inf` 페널티로 완전 금지

---

## 실행 순서

1. **데이터 검증**: `python check.py` (pkl_path 수정 필요)
2. **그룹화 실행**: `python code1.py` (pkl_path 수정 필요)
3. **엑셀 변환**: `python export_to_excel.py` (pkl_path 수정 필요)

---

## 주요 하이퍼파라미터

- **group_size**: 8 (고정, DRAM 적층 층 수)
- **lambda1, lambda2, lambda3**: 0.35, 0.45, 0.20 (cost function 가중치)
- **tau**: 5.0 (그래프 시각화 임계값)
- **center_weight**: 2.0 (중심부 가중치)
- **batch_size**: 64 (feature extraction 배치 크기)
- **max_attempts**: len(remaining) * 2 (최대 그룹화 시도 횟수)

---

## 출력 파일

- **`grouped.txt`**: NumPy array 형식의 그룹 데이터
- **`grouped_data.xlsx`**: 엑셀 형식의 상세 그룹 데이터


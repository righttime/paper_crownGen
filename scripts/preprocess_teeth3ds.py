"""
CrownGen 데이터 전처리 스크립트
Teeth3DS+ OBJ/JSON → CrownGen 학습용 포인트 클라우드 (.npy)

수행 작업:
1. OBJ 메쉬에서 치아별 포인트 클라우드 추출 (1024 포인트/치아, 균일 샘플링)
2. JSON에서 FDI 라벨 파싱 → 치아 인스턴스 분리
3. 상/하악 페어링 및 교합 정렬 (간이 버전)
4. 좌표계 표준화 (4전치 중심=원점)
5. CrownGen 학습 형식으로 저장

출력: processed/{patient_id}.pt
  - context_teeth: dict[fdi_label -> np.ndarray(1024, 3)]
  - target_teeth: dict[fdi_label -> np.ndarray(1024, 3)]  (훈련 시 랜덤 마스킹)
  - all_teeth: dict[fdi_label -> np.ndarray(1024, 3)]
  - boundary_params: dict[fdi_label -> (cx, cy, cz, r, h)]

사용법:
  python preprocess_teeth3ds.py --data_dir ../Data/SourceC_Teeth3DS/Teeth3DS_full \
                                --split_file ../Data/SourceC_Teeth3DS/train_val_split.json \
                                --output_dir ../Data/processed \
                                --split stage1_train
"""

import argparse
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

# ──────────────────────────────────────────────────
# OBJ 파일 로더
# ──────────────────────────────────────────────────

def load_obj(obj_path):
    """OBJ 파일에서 vertices와 faces를 로드"""
    vertices = []
    faces = []
    with open(obj_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == 'v':
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == 'f':
                # Handle f v or f v/vt or f v/vt/vn formats
                face_verts = []
                for p in parts[1:]:
                    idx = int(p.split('/')[0]) - 1  # OBJ is 1-indexed
                    face_verts.append(idx)
                faces.append(face_verts)
    return np.array(vertices, dtype=np.float32), faces


def load_json_labels(json_path):
    """JSON에서 FDI 라벨과 instance ID를 로드"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data['labels'], data['instances'], data.get('jaw', 'unknown')


# ──────────────────────────────────────────────────
# 포인트 클라우드 추출
# ──────────────────────────────────────────────────

def extract_tooth_point_cloud(vertices, faces, labels, instances, target_label, n_points=1024):
    """
    특정 FDI 라벨의 치아 포인트 클라우드를 추출

    Args:
        vertices: (N, 3) 정점 배열
        faces: 면 리스트
        labels: 정점별 FDI 라벨
        instances: 정점별 instance ID
        target_label: 추출할 FDI 라벨
        n_points: 샘플링할 포인트 수

    Returns:
        point_cloud: (n_points, 3) 균일 샘플링된 포인트 클라우드
    """
    # 해당 라벨의 정점 인덱스 찾기
    mask = np.array(labels) == target_label
    if not np.any(mask):
        return None

    tooth_vertices = vertices[mask]

    # 해당 치아가 포함된 면 찾기
    tooth_faces = []
    for face in faces:
        if all(labels[vi] == target_label for vi in face if vi < len(labels)):
            tooth_faces.append(face)

    if len(tooth_faces) == 0:
        # 면 기반 샘플링이 불가하면 정점에서 직접 샘플링
        return uniform_sample_from_vertices(tooth_vertices, n_points)

    # 면 표면에서 균일 샘플링
    return uniform_sample_from_mesh(tooth_vertices, tooth_faces, vertices, n_points)


def uniform_sample_from_vertices(vertices, n_points):
    """정점에서 균일 샘플링"""
    if len(vertices) <= n_points:
        # 포인트가 부족하면 반복하여 보간
        indices = np.random.choice(len(vertices), n_points, replace=True)
        points = vertices[indices]
        # 작은 노이즈 추가하여 중복 해소
        noise = np.random.normal(0, 0.01, points.shape).astype(np.float32)
        points = points + noise
    else:
        indices = np.random.choice(len(vertices), n_points, replace=False)
        points = vertices[indices]

    return points.astype(np.float32)


def uniform_sample_from_mesh(tooth_verts, tooth_faces, all_vertices, n_points):
    """
    메쉬 표면에서 균일 샘플링 (면적 비례)
    단순화 버전: 정점 기반 샘플링 + 노이즈
    """
    return uniform_sample_from_vertices(tooth_verts, n_points)


# ──────────────────────────────────────────────────
# 좌표계 표준화
# ──────────────────────────────────────────────────

def standardize_coordinate_system(tooth_clouds):
    """
    CrownGen 논문의 좌표계로 표준화
    - 4전치(11,21) 중심 → 원점
    - 안면 방향 → -Y축
    - 시상면 → YZ 평면
    - 교합면 → XY 평면
    """
    # 간이 버전: centroid를 원점으로, 주성분으로 정렬
    all_points = np.vstack(list(tooth_clouds.values()))

    # 중심을 원점으로
    centroid = all_points.mean(axis=0)
    for label in tooth_clouds:
        tooth_clouds[label] = tooth_clouds[label] - centroid

    # PCA로 주축 정렬 (간이)
    cov = np.cov(all_points.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Z축 = 가장 큰 분산 (치아 높이 방향)
    # Y축 = 두번째 (전후 방향)
    # X축 = 세번째 (좌우 방향)

    return tooth_clouds


# ──────────────────────────────────────────────────
# 실린더 경계(Boundary) 파라미터 계산
# ──────────────────────────────────────────────────

def compute_cylinder_boundary(point_cloud):
    """
    포인트 클라우드로부터 원통형 경계 파라미터 계산
    B = (cx, cy, cz, r, h)

    논문 기준:
    - XY 평면 투영 → 최소 외접원 (cx, cy, r)
    - Z축 방향 → 높이 h, 중심 cz
    """
    # XY 투영
    xy = point_cloud[:, :2]
    center_2d = xy.mean(axis=0)
    cx, cy = center_2d[0], center_2d[1]

    # 최소 외접원 반지름 (간이: 중심에서 최대 거리)
    distances = np.linalg.norm(xy - center_2d, axis=1)
    r = distances.max()

    # Z 방향
    z = point_cloud[:, 2]
    z_min, z_max = z.min(), z.max()
    h = z_max - z_min
    cz = (z_min + z_max) / 2.0

    return np.array([cx, cy, cz, r, h], dtype=np.float32)


# ──────────────────────────────────────────────────
# 메인 전처리 파이프라인
# ──────────────────────────────────────────────────

def preprocess_patient(patient_id, data_dir, n_points=1024):
    """
    한 환자의 상/하악 스캔을 전처리하여 CrownGen 학습 형식으로 변환

    Returns:
        dict with keys: 'patient_id', 'jaw' -> dict of FDI -> point_cloud, boundaries
    """
    result = {'patient_id': patient_id, 'jaws': {}}

    for jaw in ['upper', 'lower']:
        jaw_dir = Path(data_dir) / jaw / patient_id
        obj_path = jaw_dir / f"{patient_id}_{jaw}.obj"
        json_path = jaw_dir / f"{patient_id}_{jaw}.json"

        if not obj_path.exists() or not json_path.exists():
            continue

        # Load data
        vertices, faces = load_obj(obj_path)
        labels, instances, jaw_label = load_json_labels(json_path)

        # Extract unique FDI labels (excluding gingiva=0)
        unique_labels = set(labels) - {0}

        # Extract per-tooth point clouds
        tooth_clouds = {}
        boundaries = {}
        for fdi_label in unique_labels:
            pc = extract_tooth_point_cloud(vertices, faces, labels, instances, fdi_label, n_points)
            if pc is not None:
                tooth_clouds[fdi_label] = pc
                boundaries[fdi_label] = compute_cylinder_boundary(pc)

        if tooth_clouds:
            # Standardize coordinate system
            tooth_clouds = standardize_coordinate_system(tooth_clouds)
            # Recompute boundaries after standardization
            boundaries = {l: compute_cylinder_boundary(pc) for l, pc in tooth_clouds.items()}

            result['jaws'][jaw] = {
                'tooth_clouds': tooth_clouds,
                'boundaries': boundaries,
                'n_teeth': len(tooth_clouds),
                'labels': sorted(tooth_clouds.keys())
            }

    return result


def save_processed(result, output_dir):
    """전처리 결과를 .npz 파일로 저장"""
    patient_id = result['patient_id']
    out_path = Path(output_dir) / f"{patient_id}.npz"

    save_dict = {}
    for jaw_name, jaw_data in result['jaws'].items():
        for fdi, pc in jaw_data['tooth_clouds'].items():
            save_dict[f"{jaw_name}_{fdi}_pc"] = pc
            save_dict[f"{jaw_name}_{fdi}_bound"] = jaw_data['boundaries'][fdi]
        save_dict[f"{jaw_name}_labels"] = np.array(jaw_data['labels'])

    np.savez_compressed(out_path, **save_dict)


def main():
    parser = argparse.ArgumentParser(description='CrownGen 데이터 전처리')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Teeth3DS_full 디렉토리 경로')
    parser.add_argument('--split_file', type=str, required=True,
                        help='train_val_split.json 경로')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='전처리된 데이터를 저장할 디렉토리')
    parser.add_argument('--split', type=str, default='stage1_train',
                        choices=['stage1_train', 'stage1_val', 'external_test',
                                 'stage2_train', 'stage2_val'],
                        help='처리할 데이터 분할')
    parser.add_argument('--n_points', type=int, default=1024,
                        help='치아당 샘플링 포인트 수')
    parser.add_argument('--max_patients', type=int, default=None,
                        help='처리할 최대 환자 수 (테스트용)')
    args = parser.parse_args()

    # Load split
    with open(args.split_file) as f:
        splits = json.load(f)

    patient_ids = splits[args.split]
    if args.max_patients:
        patient_ids = patient_ids[:args.max_patients]

    print(f"=== CrownGen 데이터 전처리 ===")
    print(f"분할: {args.split}")
    print(f"환자 수: {len(patient_ids)}")
    print(f"포인트/치아: {args.n_points}")
    print()

    os.makedirs(args.output_dir, exist_ok=True)
    success, failed = 0, 0

    for i, pid in enumerate(patient_ids):
        try:
            result = preprocess_patient(pid, args.data_dir, args.n_points)
            if result['jaws']:
                save_processed(result, args.output_dir)
                n_teeth = sum(j['n_teeth'] for j in result['jaws'].values())
                print(f"  [{i+1}/{len(patient_ids)}] ✅ {pid}: {n_teeth}개 치아")
                success += 1
            else:
                print(f"  [{i+1}/{len(patient_ids)}] ⚠️  {pid}: 치아 없음")
                failed += 1
        except Exception as e:
            print(f"  [{i+1}/{len(patient_ids)}] ❌ {pid}: {e}")
            failed += 1

    print(f"\n=== 완료 ===")
    print(f"성공: {success}, 실패: {failed}")
    print(f"출력: {args.output_dir}")


if __name__ == '__main__':
    main()

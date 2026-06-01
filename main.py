# main.py
import cv2
import pprint
from ultralytics import YOLO
from body_extractor import extract_watermelon_body
from feature_extractor import calculate_watermelon_features

# 💡 설정값 (본인의 사진 경로로 변경하세요)
WEIGHT_PATH = 'best.pt'
TEST_IMAGE = 'test1.jpg' 

print("🚀 수박 특징 추출 파이프라인 가동...")

# 1. 이미지 로드 및 AI 모델 준비
img_bgr = cv2.imread(TEST_IMAGE)
if img_bgr is None:
    print(f"❌ 이미지를 찾을 수 없습니다: {TEST_IMAGE}")
    exit()

vision_model = YOLO(WEIGHT_PATH)

# 2. [Step 1] 수박 몸통 마스크 추출
print("🔍 1단계: 수박 형태 정밀 추출 중... (창을 닫으면 다음 단계로 넘어갑니다)")
# 🌟 visualize=True 옵션을 켰습니다!
solid_body_mask, error = extract_watermelon_body(img_bgr, vision_model, visualize=False)

if error:
    print(f"❌ 1단계 실패: {error}")
else:
    # 3. [Step 2] 몸통 마스크를 넘겨주고 5대 특징 계산
    print("🧮 2단계: 줄무늬 정밀 추출 및 특징 계산 중... (창을 닫으면 결과가 출력됩니다)")
    # 🌟 여기서도 visualize=True 옵션을 켰습니다!
    features = calculate_watermelon_features(img_bgr, solid_body_mask, visualize=True)
    
    print("\n✅ [최종 추출 완료]")
    pprint.pprint(features, sort_dicts=False)
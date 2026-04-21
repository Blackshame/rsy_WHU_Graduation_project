
import os
import cv2
from ultralytics import YOLO

# ===============================
# 1. 加载模型
# ===============================
model = YOLO("weights/best.pt")

# ===============================
# 2. 餐盘结构配置
# ===============================
PLATE_CONFIG = {

    # ===== dh1：3格 =====
    "dh1": [
        ("top_left", 0.1, 0.1, 0.5, 0.45),
        ("top_right", 0.55, 0.1, 0.95, 0.45),
        ("bottom_main", 0.1, 0.5, 0.9, 0.95),
    ],

    # ===== dh2：4格 =====
    "dh2": [
        ("top_left", 0.2, 0.1, 0.55, 0.45),
        ("top_right", 0.6, 0.1, 0.95, 0.45),
        ("bottom_left", 0.2, 0.55, 0.45, 1.0),
        ("bottom_right", 0.48, 0.55, 0.8, 1.0),
    ],

    # ===== dh3：5格 =====
    "dh3": [
        ("左上", 0.0, 0.0, 0.33, 0.5),
        ("中上", 0.33, 0.0, 0.66, 0.5),
        ("右上", 0.66, 0.0, 1.0, 0.5),
        ("左下", 0.0, 0.5, 0.33, 1.0),
        ("右下（主食）", 0.33, 0.5, 1.0, 1.0),
    ]
}

# ===============================
# 3. 食物热量表（你可以随便改）
# 单位：kcal / 100g
# ===============================
FOOD_CALORIES = {
    "Abalone": 55,
    "Bean_curd": 48,
    "Beef_Seasoned_with_Soy_Sauce": 246,
    "Beer_duck": 145,
    "Biscuits": 435,
    "Black_bone_chicken_soup": 21,
    "Black_Fungus_in_Vinegar_Sauce": 37,
    "Boiled_chicken": 106,
    "Boiled_Fish_with_Picked_Cabbage_and_Chili": 65,
    "Boiled_Shredded_pork_in_chili_oil": 143,
    "Borsch": 39,
    "Braised_beans_with_potato": 48,
    "Braised_beef": 113,
    "Braised_beef_noodle": 69,
    "Braised_Fungus_with_pork_slice": 97,
    "Braised_Hairtail_in_Brown_Sauce": 75,
    "Braised_pig_feet_with_soy_sauce": 161,
    "Braised_pork": 488,
    "Braised_Pork_with_Vermicelli": 85,
    "Braised_Shrimp_in_chili_oil": 109,
    "Braised_spareribs_with_kelp": 66,
    "Bread": 313,
    "Broccoli_with_Oyster_Sauce": 46,
    "Celery_and_tofu": 92,
    "Cheese_Shrimp_Meat": 245,
    "Chicken_Feet_with_black_bean_sauce": 113,
    "Chicken_Feet_with_Pickled_Peppers": 156,
    "Chiffon_Cake": 348,
    "Chinese_hamburger": 198,
    "Chinese_Yam_in_Hot_Toffee": 201,
    "Chongqing_Hot_and_Sour_Rice_Noodles": 111,
    "Cola_Chicken_wings": 131,
    "Cold_noodles": 167,
    "Cold_Rice_Noodles": 190,
    "Corn_and_sparerib_soup": 48,
    "Crab": 47,
    "Cripsy_sweet_&_sour_pork_slices": 124,
    "Croissant": 504,
    "Crucian_and_Bean_Curd_Soup": 50,
    "Cucumber_in_Sauce": 40,
    "Deep_Fried_lotus_root": 184,
    "Deep-Fried_Dough_Sticks": 388,
    "Double_cooked_pork_slices": 444,
    "Double_skin_milk": 80,
    "Dough_Drop_and_Assorted_Vegetable_Soup": 152,
    "Duck_Blood_in_Chili_Sauce": 119,
    "Dumplings": 198,
    "Egg_pie_cake": 200,
    "Egg_pudding": 91,
    "Egg_Tart": 233,
    "Eggplant_with_mince_pork": 114,
    "Fish_Filets_in_Hot_Chili_Oil": 63,
    "French_fries": 182,
    "Fried_beans": 41,
    "Fried_chicken_drumsticks": 180,
    "Fried_Dumplings": 183,
    "Fried_Lamb_with_Cumin": 120,
    "Fried_Potato_Green_Pepper&Eggplant": 55,
    "Fried_Sweet_and_Sour_Tenderloin": 183,
    "Fried_Tofu": 98,
    "Fried_Yam": 57,
    "Fruit_salad": 70,
    "Gizzard": 85,
    "Home_style_sauteed_Tofu": 99,
    "Kung_Pao_Chicken": 168,
    "Lamb_shashlik": 210,
    "Laver_rice": 145,
    "Leek_box": 211,
    "Lettuce_shredded_meat": 93,
    "Lettuce_with_smashed_garlic": 22,
    "Lotus_root": 75,
    "Lotus_Root_and_Rib_soup": 27,
    "Mapo_Tofu": 120,
    "Marinated_Egg": 121,
    "Mashed_garlic_eggplant": 36,
    "Mashed_potatoes": 90,
    "Millet_congee": 46,
    "Minced_Pork_Congee_with_Preserved_Egg": 47,
    "Noodles_with_egg_and_tomato": 87,
    "Noodles_with_tomato_sauce": 105,
    "Oyster_mushroom": 75,
    "Pan_fried_potato": 111,
    "Pig_ears": 133,
    "Pine_cake_with_Diced_Scallion": 219,
    "Pipi_shrimp":25,
    "Poached_Egg": 195,
    "Pork_liver": 127,
    "Pork_ribs_soup_with_radish": 45,
    "Pork_with_salted_vegetable": 382,
    "Pork_wonton": 108,
    "Pot_bag_meat": 197,
    "Potato_omelet": 119,
    "Potato_silk": 90,
    "Pumpkin_pie": 105,
    "Qishan_noodles": 164,
    "Rice": 116,
    "Rice_porridge": 59,
    "Roast_goose": 187,
    "Saute_Spicy_Chicken": 85,
    "Saute_vegetable": 35,
    "Sauted_Chinese_Greens_with_Mushrooms": 38,
    "Sauteed_bean_sprouts": 57,
    "Sauteed_Beef_Fillet_with_Hot_Green_Pepper": 95,
    "Sauteed_broad_beans": 58,
    "Sauteed_Lettuce_in_Oyster_Sauce": 38,
    "Sauteed_Lily_Bulbs_and_Celery": 78,
    "Sauteed_Shredded_Pork_in_Sweet_Bean_Sauce": 197,
    "Sauteed_Shrimp_meat": 170,
    "Sauteed_Sliced_Lamb_with_Scallion": 125,
    "Sauteed_Sliced_Pork,Eggs_and_Black_Fungus": 126,
    "Sauteed_spainch": 49,
    "Sauteed_Sweet_Corn_with_Pine_Nuts": 101,
    "Sauteed_Vermicelli_with_Spicy_Minced_Pork": 236,
    "Scallop_in_Shell": 247,
    "Scalloped_pork_or_lamb_kidneys": 131,
    "Scrambled_Egg_with_cucumber": 52,
    "Scrambled_Egg_with_Leek": 88,
    "Scrambled_egg_with_tomato": 63,
    "Seaweed_and_Egg_Soup": 38,
    "Sesame_seed_cake": 240,
    "Shredded_cabbage": 45,
    "Shredded_chicken": 111,
    "Shredded_pork_and_green_pepper": 105,
    "Shredded_pork_with_bean": 98,
    "Shredded_Pork_with_Vegetables": 129,
    "Shrimp_broccoli": 51,
    "Shrimp_Duplings": 153,
    "Sirloin_tomatoes": 164,
    "Soda_biscuit": 408,
    "Sour_cabbage": 45,
    "Soy_sauce_chicken": 79,
    "Soybean": 110,
    "Spicy_cabbage": 37,
    "Spicy_Chicken": 136,
    "Spicy_crayfish": 71,
    "Spicy_pot": 76,
    "Spicy_shrimp": 56,
    "Steamed_Baby_Cabbage": 78,
    "Steamed_Bun_Stuffed": 234,
    "Steamed_Chicken_with_Chili_Sauce": 108,
    "Steamed_Chicken_with_Mushroom": 177,
    "Steamed_egg_custard": 56,
    "Steamed_Fish_Head_with_Diced_Hot_Red_Peppers": 80,
    "Steamed_Perch": 66,
    "Steamed_Pork_Dumplings": 224,
    "Steamed_pork_with_rice_powder": 218,
    "Steamed_shrimp_with_garlic_and_vermicelli": 101,
    "Steamed_stuffed_bun": 223,
    "Steamed_vermicelli_roll": 133,
    "Stewed_Chicken_with_Three_Cups_Sauce": 92,
    "Stewed_Pork_Ball_in_Brown_Sauce": 234,
    "Stewed_sirloin_potatoes": 117,
    "Stinky_tofu": 138,
    "Stone_pot_of_rice": 150,
    "Sweet_and_sour_fish": 74,
    "Sweet_and_sour_spareribs": 250,
    "Sweet_potato_porridge": 40,
    "Sweet_stewed_snow_pear": 96,
    "Tang-yuan": 275,
    "Tiger_lily_buds_in_Baconic": 97,
    "Tomato_and_Egg_Soup": 19,
    "Tomato_salad": 30,
    "Tripe": 68,
    "White_fungus_soup": 18,
    "White_gourd_soup": 14,
    "Yangzhou_fried_rice": 127,
    "Yuba_salad": 186,
    "Yu-Shiang_Eggplant": 114,
    "Yu-Shiang_Shredded_Pork": 141,
}

# ===============================
# 4. 固定重量 不同餐盘的格子（g）
# 单位：g
# ===============================
CANTEEN_WEIGHT = {

    # ===== dh1（三格）=====
    "dh1": {
        "左上": 150,
        "右上": 150,
        "下中（主食）": 250,
    },

    # ===== dh2（四格）=====
    "dh2": {
        "左上": 120,
        "右上": 120,
        "左下": 150,
        "右下": 150,
    },

    # ===== dh3（五格）=====
    "dh3": {
        "左上": 100,
        "中上": 100,
        "右上": 100,
        "左下": 130,
        "右下（主食）": 250,
    }
}
# ===============================
# 5. 输入图片路径（改这里）
# ===============================
image_path = "images/dh1/food1_blur.jpg"

# ===============================
# 6. 自动识别餐盘类型
# ===============================
canteen_name = os.path.basename(os.path.dirname(image_path))
print("识别餐盘:", canteen_name)

if canteen_name not in PLATE_CONFIG:
    raise ValueError("未定义该食堂的餐盘结构")

# ===============================
# 7. 读取图片
# ===============================
image = cv2.imread(image_path)

if image is None:
    raise ValueError("图片路径错误")

h, w = image.shape[:2]

regions = PLATE_CONFIG[canteen_name]

# ===============================
# 8. 分类 + 去重
# ===============================
results = []
used_labels = set()

for region_name, x1r, y1r, x2r, y2r in regions:

    x1 = int(x1r * w)
    y1 = int(y1r * h)
    x2 = int(x2r * w)
    y2 = int(y2r * h)

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        continue

    crop_resized = cv2.resize(crop, (224, 224))

    result = model(crop_resized, verbose=False)

    probs = result[0].probs
    names = result[0].names

    selected_label = None
    selected_conf = 0

    # 优先选不重复类别
    for idx in probs.top5:
        label = names[idx]
        conf = probs.data[idx].item()

        if label not in used_labels:
            selected_label = label
            selected_conf = conf
            used_labels.add(label)
            break

    # fallback（如果都重复）
    if selected_label is None:
        idx = probs.top1
        selected_label = names[idx]
        selected_conf = probs.top1conf.item()

    # ===============================
    # 9. 热量计算
    # ===============================
    weight = CANTEEN_WEIGHT[canteen_name].get(region_name, 150)

    kcal_per_100g = FOOD_CALORIES.get(selected_label, 150)

    calories = kcal_per_100g * weight / 100

    results.append({
        "region": region_name,
        "label": selected_label,
        "conf": selected_conf,
        "weight": weight,
        "calories": calories,
        "box": (x1, y1, x2, y2)
    })

# ===============================
# 10. 可视化
# ===============================
for det in results:
    x1, y1, x2, y2 = det["box"]
    # ===== 画框（关键！你之前漏了这个）=====
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)


    # ===== 第一行：类别 + 置信度 =====
    cv2.putText(
        image,
        f"{det['label']} {det['conf']:.2f}",
        (x1, y1 - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    # ===== 第二行：热量 =====
    cv2.putText(
        image,
        f"{det['calories']:.0f} kcal",
        (x1, y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        det["region"],
        (x1, y2 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 0),
        2
    )

cv2.imshow("Result", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ===============================
# 11. 输出结果
# ===============================
print("\n识别结果 + 热量估算：")

total_calories = 0

for det in results:
    print(f"{det['region']}：{det['label']} "
          f"{det['weight']}g "
          f"{det['calories']:.1f} kcal")

    total_calories += det["calories"]

print(f"\n🍱 总热量：{total_calories:.1f} kcal")

'''
import torch
import cv2
import numpy as np
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator



# ===============================
# 1. 初始化
# ===============================

device = "cuda" if torch.cuda.is_available() else "cpu"
print("使用设备:", device)

# 加载 SAM
sam = sam_model_registry["vit_b"](checkpoint="weights/sam_vit_b_01ec64.pth")
sam.to(device)
mask_generator = SamAutomaticMaskGenerator(sam)

# 加载 YOLOv8 分类模型
model = YOLO("weights/best.pt")

# ===============================
# 2. 读取图片
# ===============================

image_path = "images/food1.jpg"
image = cv2.imread(image_path)

if image is None:
    raise ValueError("图片路径错误，请检查 images/food.jpg")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# ===============================
# 3. SAM 分割
# ===============================

print("正在进行 SAM 分割...")
masks = mask_generator.generate(image_rgb)
print("检测到 mask 数量:", len(masks))

# ===============================
# 4. 遍历每个区域 + 分类
# ===============================

results_list = []

for mask in masks:
    x, y, w, h = mask["bbox"]
    area = mask["area"]

    # 过滤小区域（很重要）
    if area < 5000:
        continue

    crop = image_rgb[y:y+h, x:x+w]

    # 防止裁剪异常
    if crop.size == 0:
        continue

    # resize 到分类模型输入
    crop_resized = cv2.resize(crop, (224, 224))

    # ===============================
    # YOLO 分类
    # ===============================
    result = model(crop_resized, verbose=False)

    top1 = result[0].probs.top1
    conf = result[0].probs.top1conf.item()
    label = result[0].names[top1]

    # 过滤低置信度
    if conf < 0.3:
        continue

    results_list.append((label, conf, (x, y, w, h)))

# ===============================
# 5. 去重（简单版）
# ===============================

final_results = []
seen_boxes = []

for label, conf, box in results_list:
    x, y, w, h = box

    duplicate = False
    for bx in seen_boxes:
        # 简单 IoU 判断
        if abs(x - bx[0]) < 20 and abs(y - bx[1]) < 20:
            duplicate = True
            break

    if not duplicate:
        final_results.append((label, conf, box))
        seen_boxes.append(box)

# ===============================
# 6. 可视化结果
# ===============================

for label, conf, (x, y, w, h) in final_results:
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.putText(
        image,
        f"{label}:{conf:.2f}",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )


# ===============================
# 7. 显示结果
# ===============================

cv2.imshow("Food Detection Result", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ===============================
# 8. 控制台输出
# ===============================

print("\n识别结果：")
for label, conf, _ in final_results:
    print(f"{label} ({conf:.2f})")
'''

import os
import cv2
import numpy as np
from ultralytics import YOLO

# ============================================================
# 【第四章核心算法代码实现：基于空间分布先验的区域感知膳食评估】
# ============================================================

# ------------------------------------------------------------
# 1. 加载轻量化感知模型 (对应 4.1.1 节 YOLOv8s-cls)
# ------------------------------------------------------------
model = YOLO("weights/best.pt")

# ------------------------------------------------------------
# 2. 空间分布先验配置 (对应 4.2.1 节：图像空间拓扑解耦)
# 格式：("区域名称", x_min_ratio, y_min_ratio, x_max_ratio, y_max_ratio)
# ------------------------------------------------------------
PLATE_CONFIG = {
    "dh1": [
        ("top_left", 0.1, 0.1, 0.5, 0.45),
        ("top_right", 0.55, 0.1, 0.95, 0.45),
        ("bottom_main", 0.1, 0.5, 0.9, 0.95),
    ],
    "dh2": [
        ("top_left", 0.2, 0.1, 0.551, 0.45),
        ("top_right", 0.6, 0.1, 0.95, 0.45),
        ("bottom_left", 0.2, 0.55, 0.45, 1.0),
        ("bottom_right", 0.48, 0.55, 0.8, 1.0),
    ],
    "dh3": [
        ("左上", 0.0, 0.0, 0.331, 0.5),
        ("中上", 0.33, 0.0, 0.66, 0.5),
        ("右上", 0.66, 0.0, 1.0, 0.5),
        ("左下", 0.0, 0.5, 0.33, 1.0),
        ("右下（主食）", 0.33, 0.5, 1.0, 1.0),
    ]
}

# ------------------------------------------------------------
# 3. 物理尺度先验矩阵 (对应 4.2.3 节第一阶段：物理尺度恢复 S_phys)
# 单位：cm^2 (餐盘各格子的真实物理底面积)
# ------------------------------------------------------------
PLATE_AREA_CM2 = {
    "dh1": {"top_left": 120.0, "top_right": 120.0, "bottom_main": 350.0},
    "dh2": {"top_left": 100.0, "top_right": 100.0, "bottom_left": 150.0, "bottom_right": 150.0},
    "dh3": {"左上": 80.0, "中上": 80.0, "右上": 80.0, "左下": 120.0, "右下（主食）": 300.0}
}

# ------------------------------------------------------------
# 4. 语义耦合先验字典 (对应 4.2.3 节第二阶段与新增逻辑)
# ------------------------------------------------------------

# 4.1 等效高度先验 h_prior (单位: cm)
FOOD_HEIGHT_PRIOR = {
    # ----- 主食堆叠类 (2.5 - 4.0 cm) -----
    "Rice": 2.5,
    "Yangzhou_fried_rice": 3.0,
    "Chinese_hamburger": 3.0, # 肉夹馍
    "Steamed_Bun_Stuffed": 3.5, # 包子
    "Steamed_stuffed_bun": 3.5,
    "Croissant": 3.0,
    "Bread": 4.0,
    "Stone_pot_of_rice": 3.5, # 石锅拌饭铺得稍平
    "Noodles_with_egg_and_tomato": 3.5,
    "Noodles_with_tomato_sauce": 3.5,
    "Braised_beef_noodle": 3.5,
    "Qishan_noodles": 3.5,
    "Chongqing_Hot_and_Sour_Rice_Noodles": 3.5,
    "Cold_noodles": 3.0,
    "Cold_Rice_Noodles": 3.0,

    # ----- 大块肉类/带骨/立体状 (3.0 - 4.0 cm) -----
    "Braised_pork": 3.5, # 红烧肉
    "Braised_pig_feet_with_soy_sauce": 4.0, # 猪蹄
    "Beer_duck": 3.5,
    "Cola_Chicken_wings": 3.0,
    "Fried_chicken_drumsticks": 3.8, # 炸鸡腿
    "Sweet_and_sour_spareribs": 3.5, # 糖醋排骨
    "Braised_spareribs_with_kelp": 3.5,
    "Stewed_Pork_Ball_in_Brown_Sauce": 4.0, # 四喜丸子/红烧狮子头
    "Roast_goose": 3.5,
    "Steamed_pork_with_rice_powder": 3.5, # 粉蒸肉
    "Pot_bag_meat": 3.0, # 锅包肉
    "Cripsy_sweet_&_sour_pork_slices": 3.0,
    "Fried_Sweet_and_Sour_Tenderloin": 3.0,
    "Braised_beef": 3.0,
    "Abalone": 3.0, # 鲍鱼
    "Crab": 4.0, # 螃蟹
    "Scallop_in_Shell": 3.0,
    "Pipi_shrimp": 3.0,

    # ----- 常规炒菜/碎肉/蔬菜/小块 (2.0 - 3.0 cm) -----
    "Saute_vegetable": 2.5,
    "Broccoli_with_Oyster_Sauce": 2.5,
    "Sauteed_spainch": 2.5,
    "Sauted_Chinese_Greens_with_Mushrooms": 2.5,
    "Lettuce_with_smashed_garlic": 2.5,
    "Sauteed_Lettuce_in_Oyster_Sauce": 2.5,
    "Shredded_cabbage": 2.5,
    "Sour_cabbage": 2.5,
    "Spicy_cabbage": 2.0,
    "Yu-Shiang_Shredded_Pork": 2.5, # 鱼香肉丝
    "Double_cooked_pork_slices": 2.5, # 回锅肉
    "Sauteed_Shredded_Pork_in_Sweet_Bean_Sauce": 2.5, # 京酱肉丝
    "Shredded_pork_and_green_pepper": 2.5,
    "Lettuce_shredded_meat": 2.5,
    "Kung_Pao_Chicken": 2.5, # 宫保鸡丁
    "Saute_Spicy_Chicken": 2.5, # 辣子鸡
    "Spicy_Chicken": 2.5,
    "Boiled_chicken": 3.0, # 白切鸡
    "Soy_sauce_chicken": 3.0,
    "Steamed_Chicken_with_Chili_Sauce": 2.5, # 口水鸡
    "Mapo_Tofu": 2.2, # 麻婆豆腐偏软摊平
    "Home_style_sauteed_Tofu": 2.5,
    "Fried_Tofu": 2.5,
    "Stinky_tofu": 2.5,
    "Bean_curd": 2.0,
    "Scrambled_egg_with_tomato": 2.5,
    "Scrambled_Egg_with_Leek": 2.5,
    "Scrambled_Egg_with_cucumber": 2.5,
    "Potato_silk": 2.5, # 土豆丝
    "Pan_fried_potato": 2.5,
    "Mashed_potatoes": 2.5,
    "Fried_Potato_Green_Pepper&Eggplant": 2.8, # 地三鲜
    "Yu-Shiang_Eggplant": 2.5,
    "Mashed_garlic_eggplant": 2.0,
    "Eggplant_with_mince_pork": 2.5,
    "Boiled_Fish_with_Picked_Cabbage_and_Chili": 3.0, # 酸菜鱼
    "Fish_Filets_in_Hot_Chili_Oil": 3.0, # 水煮鱼
    "Steamed_Perch": 3.0, # 清蒸鲈鱼
    "Sweet_and_sour_fish": 3.0,
    "Braised_Hairtail_in_Brown_Sauce": 2.5, # 带鱼
    "Sauteed_Shrimp_meat": 2.5,
    "Shrimp_broccoli": 2.4,
    "Cheese_Shrimp_Meat": 2.5,
    "Spicy_crayfish": 3.5, # 小龙虾
    "Spicy_shrimp": 2.5,
    "Braised_Shrimp_in_chili_oil": 2.5,
    "Steamed_shrimp_with_garlic_and_vermicelli": 2.5,
    "Braised_Pork_with_Vermicelli": 2.5,
    "Sauteed_Vermicelli_with_Spicy_Minced_Pork": 2.5, # 蚂蚁上树
    "Lamb_shashlik": 2.0, # 羊肉串
    "Fried_Lamb_with_Cumin": 2.5,
    "Sauteed_Sliced_Lamb_with_Scallion": 2.5,
    "Beef_Seasoned_with_Soy_Sauce": 2.0, # 酱牛肉切片
    "Sauteed_Beef_Fillet_with_Hot_Green_Pepper": 2.5,
    "Stewed_sirloin_potatoes": 3.0,
    "Sirloin_tomatoes": 3.0,
    "Boiled_Shredded_pork_in_chili_oil": 3.0, # 水煮肉片
    "Pork_with_salted_vegetable": 3.0, # 梅菜扣肉
    "Sauteed_Sliced_Pork,Eggs_and_Black_Fungus": 2.5, # 木须肉
    "Braised_Fungus_with_pork_slice": 2.5,
    "Black_Fungus_in_Vinegar_Sauce": 2.5,
    "Oyster_mushroom": 2.5,
    "Sauteed_bean_sprouts": 2.5,
    "Fried_beans": 2.5,
    "Sauteed_broad_beans": 2.5,
    "Braised_beans_with_potato": 2.5,
    "Soybean": 2.0,
    "Celery_and_tofu": 2.5,
    "Sauteed_Lily_Bulbs_and_Celery": 2.5,
    "Sauteed_Sweet_Corn_with_Pine_Nuts": 2.0, # 松仁玉米摊得平
    "Lotus_root": 2.5,
    "Fried_Yam": 2.5,
    "Chinese_Yam_in_Hot_Toffee": 3.0, # 拔丝山药
    "Deep_Fried_lotus_root": 2.5,
    "Tomato_salad": 2.5,
    "Cucumber_in_Sauce": 2.5,
    "Fruit_salad": 3.0,
    "Yuba_salad": 2.5,
    "Pig_ears": 2.0,
    "Pork_liver": 2.5,
    "Scalloped_pork_or_lamb_kidneys": 2.5,
    "Tripe": 2.5,
    "Gizzard": 2.5,
    "Duck_Blood_in_Chili_Sauce": 2.5, # 毛血旺
    "Steamed_Fish_Head_with_Diced_Hot_Red_Peppers": 3.5, # 剁椒鱼头
    "Chicken_Feet_with_Pickled_Peppers": 2.5,
    "Chicken_Feet_with_black_bean_sauce": 2.5,
    "Stewed_Chicken_with_Three_Cups_Sauce": 3.0, # 三杯鸡
    "Steamed_Chicken_with_Mushroom": 3.0,
    "Spicy_pot": 3.0, # 麻辣香锅

    # ----- 汤羹粥类 (1.5 - 2.5 cm，受限于餐格深度) -----
    "Tomato_and_Egg_Soup": 2.0,
    "Seaweed_and_Egg_Soup": 2.0,
    "Corn_and_sparerib_soup": 2.5,
    "Lotus_Root_and_Rib_soup": 2.5,
    "Pork_ribs_soup_with_radish": 2.5,
    "Black_bone_chicken_soup": 2.5,
    "Crucian_and_Bean_Curd_Soup": 2.5,
    "White_gourd_soup": 2.0,
    "White_fungus_soup": 2.0,
    "Borsch": 2.0, # 罗宋汤
    "Dough_Drop_and_Assorted_Vegetable_Soup": 2.0, # 疙瘩汤
    "Sweet_stewed_snow_pear": 3.0, # 冰糖雪梨(可能有半个梨)
    "Rice_porridge": 2.0,
    "Millet_congee": 2.0,
    "Sweet_potato_porridge": 2.0,
    "Minced_Pork_Congee_with_Preserved_Egg": 2.0, # 皮蛋瘦肉粥

    # ----- 平铺扁平/糕点点心类 (1.0 - 2.0 cm) -----
    "Poached_Egg": 1.2, # 荷包蛋
    "Marinated_Egg": 2.5, # 卤蛋(整颗)
    "Potato_omelet": 1.5, # 土豆煎饼
    "Leek_box": 2.0, # 韭菜盒子
    "Pine_cake_with_Diced_Scallion": 1.5, # 葱花饼
    "Sesame_seed_cake": 2.0, # 烧饼
    "Deep-Fried_Dough_Sticks": 2.5, # 油条
    "Egg_pie_cake": 1.5, # 鸡蛋灌饼
    "Dumplings": 2.0, # 水饺
    "Fried_Dumplings": 2.0, # 煎饺
    "Shrimp_Duplings": 2.0, # 虾饺
    "Pork_wonton": 2.0,
    "Steamed_vermicelli_roll": 1.5, # 肠粉
    "Tang-yuan": 2.0, # 汤圆
    "Steamed_egg_custard": 2.0, # 鸡蛋羹
    "Double_skin_milk": 2.0, # 双皮奶
    "Egg_pudding": 2.0,
    "Egg_Tart": 2.0,
    "Chiffon_Cake": 4.0, # 戚风蛋糕比较高
    "Pumpkin_pie": 1.5,
    "Biscuits": 1.0,
    "Soda_biscuit": 1.0,
    "French_fries": 2.5,
    "Laver_rice": 2.0, # 紫菜包饭
    "Steamed_Baby_Cabbage": 2.0,
    "Tiger_lily_buds_in_Baconic": 2.5,
    "Shredded_chicken": 2.5,
    # ... 可继续补充 ...
}
DEFAULT_HEIGHT = 2.5  # 缺省高度

# 4.2 物理密度先验 rho (单位: g/cm^3)
FOOD_DENSITY = {
    # ----------------------------------------------------
    # 类群 1：高孔隙率烘焙与油炸面食 (极低密度: 0.3 - 0.65)
    # 物理特性：内部充满气泡或孔洞，体积大但质量极轻
    # ----------------------------------------------------
    "Chiffon_Cake": 0.30,
    "Bread": 0.35,
    "Croissant": 0.35,
    "Biscuits": 0.40,
    "Soda_biscuit": 0.40,
    "Deep-Fried_Dough_Sticks": 0.45,  # 油条
    "Sesame_seed_cake": 0.55,  # 烧饼
    "Steamed_Bun_Stuffed": 0.60,  # 包子 (发面与肉馅的综合密度)
    "Steamed_stuffed_bun": 0.60,
    "Egg_pie_cake": 0.60,  # 鸡蛋灌饼
    "Pine_cake_with_Diced_Scallion": 0.65,  # 葱花饼
    "Chinese_hamburger": 0.65,  # 肉夹馍
    "Leek_box": 0.65,  # 韭菜盒子

    # ----------------------------------------------------
    # 类群 2：带壳海鲜与松散蔬菜 (低密度: 0.65 - 0.80)
    # 物理特性：外壳占据大量无效体积，或蔬菜叶片间缝隙极大
    # ----------------------------------------------------
    "Crab": 0.55,  # 螃蟹 (大量空壳)
    "Pipi_shrimp": 0.60,  # 皮皮虾
    "Scallop_in_Shell": 0.60,  # 扇贝带壳
    "Spicy_crayfish": 0.65,  # 小龙虾
    "French_fries": 0.65,  # 薯条 (堆叠空隙大)
    "Sauteed_bean_sprouts": 0.70,  # 炒豆芽 (极度松散)
    "Broccoli_with_Oyster_Sauce": 0.75,  # 西兰花 (花冠空隙大)
    "Saute_vegetable": 0.75,  # 炒青菜
    "Sauteed_Lettuce_in_Oyster_Sauce": 0.75,
    "Sauteed_spainch": 0.75,
    "Shredded_cabbage": 0.75,
    "Steamed_Baby_Cabbage": 0.75,
    "Lettuce_with_smashed_garlic": 0.75,
    "Sour_cabbage": 0.80,
    "Spicy_cabbage": 0.80,
    "Deep_Fried_lotus_root": 0.80,  # 炸藕盒
    "Sauted_Chinese_Greens_with_Mushrooms": 0.80,

    # ----------------------------------------------------
    # 类群 3：米面主食与颗粒状菜肴 (中低密度: 0.80 - 0.85)
    # 物理特性：颗粒或面条间存在固定间隙，但整体较为贴合
    # ----------------------------------------------------
    "Yangzhou_fried_rice": 0.80,  # 炒饭比白米饭更松散
    "Sauteed_Sweet_Corn_with_Pine_Nuts": 0.80,  # 松仁玉米
    "Fried_beans": 0.80,
    "Sauteed_broad_beans": 0.80,
    "Oyster_mushroom": 0.80,
    "Rice": 0.75,
    "Laver_rice": 0.85,  # 紫菜包饭
    "Stone_pot_of_rice": 0.85,
    "Cold_noodles": 0.85,
    "Cold_Rice_Noodles": 0.85,
    "Chongqing_Hot_and_Sour_Rice_Noodles": 0.85,
    "Noodles_with_egg_and_tomato": 0.85,
    "Noodles_with_tomato_sauce": 0.85,
    "Qishan_noodles": 0.85,
    "Potato_silk": 0.85,  # 土豆丝
    "Cucumber_in_Sauce": 0.85,
    "Lotus_root": 0.85,
    "Fried_chicken_drumsticks": 0.85,  # 炸鸡腿 (带骨)
    "Saute_Spicy_Chicken": 0.85,  # 辣子鸡 (偏干柴)
    "Spicy_Chicken": 0.85,

    # ----------------------------------------------------
    # 类群 4：标准混合炒菜与软体非液体 (中高密度: 0.90 - 0.95)
    # 物理特性：带汤汁的炒菜，缝隙被油脂和水分填满
    # ----------------------------------------------------
    "Black_Fungus_in_Vinegar_Sauce": 0.90,
    "Braised_beans_with_potato": 0.90,
    "Braised_Pork_with_Vermicelli": 0.90,
    "Celery_and_tofu": 0.90,
    "Chicken_Feet_with_black_bean_sauce": 0.90,
    "Chicken_Feet_with_Pickled_Peppers": 0.90,
    "Cola_Chicken_wings": 0.90,
    "Cripsy_sweet_&_sour_pork_slices": 0.90,
    "Fried_Lamb_with_Cumin": 0.90,
    "Fried_Sweet_and_Sour_Tenderloin": 0.90,
    "Fried_Yam": 0.90,
    "Fruit_salad": 0.90,
    "Lamb_shashlik": 0.90,
    "Lettuce_shredded_meat": 0.90,
    "Pan_fried_potato": 0.90,
    "Pumpkin_pie": 0.90,
    "Sauteed_Sliced_Lamb_with_Scallion": 0.90,
    "Sauteed_Sliced_Pork,Eggs_and_Black_Fungus": 0.90,
    "Sauteed_Vermicelli_with_Spicy_Minced_Pork": 0.90,
    "Scrambled_Egg_with_cucumber": 0.90,
    "Scrambled_Egg_with_Leek": 0.90,
    "Shredded_chicken": 0.90,
    "Shrimp_broccoli": 0.90,
    "Sweet_and_sour_spareribs": 0.90,
    "Tiger_lily_buds_in_Baconic": 0.90,
    "Tomato_salad": 0.90,
    "Tripe": 0.90,
    "Yuba_salad": 0.90,
    "Sauteed_Lily_Bulbs_and_Celery": 0.90,
    "Fried_Potato_Green_Pepper&Eggplant": 0.95,  # 地三鲜
    "Double_cooked_pork_slices": 0.95,  # 回锅肉
    "Eggplant_with_mince_pork": 0.95,
    "Home_style_sauteed_Tofu": 0.95,
    "Kung_Pao_Chicken": 0.95,
    "Mashed_garlic_eggplant": 0.95,
    "Pig_ears": 0.95,
    "Sauteed_Beef_Fillet_with_Hot_Green_Pepper": 0.95,
    "Sauteed_Shredded_Pork_in_Sweet_Bean_Sauce": 0.95,
    "Sauteed_Shrimp_meat": 0.95,
    "Scalloped_pork_or_lamb_kidneys": 0.95,
    "Scrambled_egg_with_tomato": 0.95,
    "Shredded_pork_and_green_pepper": 0.95,
    "Shredded_pork_with_bean": 0.95,
    "Shredded_Pork_with_Vegetables": 0.95,
    "Sweet_and_sour_fish": 0.95,
    "Yu-Shiang_Eggplant": 0.95,
    "Yu-Shiang_Shredded_Pork": 0.95,

    # ----------------------------------------------------
    # 类群 5：汤羹粥液态与半固态食品 (基准密度: 1.0)
    # 物理特性：液体或浸没在液体中，物理特性极其接近纯水
    # ----------------------------------------------------
    "Beer_duck": 1.0,
    "Black_bone_chicken_soup": 1.0,
    "Boiled_Shredded_pork_in_chili_oil": 1.0,  # 水煮肉片
    "Borsch": 1.0,  # 罗宋汤
    "Braised_beef_noodle": 1.0,
    "Braised_Fungus_with_pork_slice": 1.0,
    "Braised_Hairtail_in_Brown_Sauce": 1.0,
    "Braised_Shrimp_in_chili_oil": 1.0,
    "Braised_spareribs_with_kelp": 1.0,
    "Corn_and_sparerib_soup": 1.0,
    "Crucian_and_Bean_Curd_Soup": 1.0,
    "Duck_Blood_in_Chili_Sauce": 1.0,
    "Egg_Tart": 1.0,  # 蛋挞馅液致密
    "Fish_Filets_in_Hot_Chili_Oil": 1.0,
    "Fried_Dumplings": 1.0,
    "Lotus_Root_and_Rib_soup": 1.0,
    "Mapo_Tofu": 1.0,
    "Millet_congee": 1.0,
    "Pork_ribs_soup_with_radish": 1.0,
    "Pork_wonton": 1.0,
    "Pot_bag_meat": 1.0,
    "Potato_omelet": 1.0,
    "Rice_porridge": 1.0,
    "Roast_goose": 1.0,
    "Seaweed_and_Egg_Soup": 1.0,
    "Sirloin_tomatoes": 1.0,
    "Soybean": 1.0,
    "Steamed_Chicken_with_Chili_Sauce": 1.0,
    "Steamed_Chicken_with_Mushroom": 1.0,
    "Steamed_Fish_Head_with_Diced_Hot_Red_Peppers": 1.0,
    "Steamed_Perch": 1.0,
    "Steamed_shrimp_with_garlic_and_vermicelli": 1.0,
    "Stewed_Chicken_with_Three_Cups_Sauce": 1.0,
    "Stinky_tofu": 1.0,
    "Sweet_stewed_snow_pear": 1.0,
    "Tomato_and_Egg_Soup": 1.0,
    "White_fungus_soup": 1.0,
    "White_gourd_soup": 1.0,
    "Boiled_Fish_with_Picked_Cabbage_and_Chili": 1.0,  # 酸菜鱼

    # ----------------------------------------------------
    # 类群 6：致密纯肉类与高密度固态食品 (高密度: 1.05 - 1.10)
    # 物理特性：肌肉纤维紧实、高淀粉压缩体，比水稍重
    # ----------------------------------------------------
    "Abalone": 1.05,  # 鲍鱼极为致密
    "Bean_curd": 1.05,  # 压实的硬豆腐
    "Beef_Seasoned_with_Soy_Sauce": 1.05,  # 酱牛肉
    "Boiled_chicken": 1.05,  # 白切鸡
    "Braised_beef": 1.05,
    "Braised_pig_feet_with_soy_sauce": 1.05,
    "Braised_pork": 1.05,  # 红烧肉
    "Cheese_Shrimp_Meat": 1.05,
    "Chinese_Yam_in_Hot_Toffee": 1.05,
    "Double_skin_milk": 1.05,
    "Dough_Drop_and_Assorted_Vegetable_Soup": 1.05,  # 疙瘩汤浓稠
    "Dumplings": 1.05,  # 水饺馅紧实沉底
    "Egg_pudding": 1.05,
    "Gizzard": 1.05,
    "Marinated_Egg": 1.05,
    "Mashed_potatoes": 1.05,  # 土豆泥极度致密
    "Minced_Pork_Congee_with_Preserved_Egg": 1.05,  # 皮蛋瘦肉粥稠厚
    "Poached_Egg": 1.05,
    "Pork_liver": 1.05,
    "Pork_with_salted_vegetable": 1.05,  # 梅菜扣肉
    "Shrimp_Duplings": 1.05,
    "Soy_sauce_chicken": 1.05,
    "Steamed_egg_custard": 1.05,
    "Steamed_Pork_Dumplings": 1.05,
    "Steamed_pork_with_rice_powder": 1.05,  # 粉蒸肉
    "Steamed_vermicelli_roll": 1.05,
    "Stewed_Pork_Ball_in_Brown_Sauce": 1.05,  # 四喜丸子
    "Stewed_sirloin_potatoes": 1.05,
    "Tang-yuan": 1.10,  # 汤圆 (糯米密度极大)
    # ... 请补充完整 ...
}
DEFAULT_DENSITY = 0.95  # 缺省密度

# 4.3 营养热量数据库 (单位: kcal/100g)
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
    # ... 可继续补充 ...
}
DEFAULT_KCAL_PER_100G = 150.0


# ------------------------------------------------------------
# 5. 工具函数：计算区域填充率 alpha (对应 4.2.3 节公式逻辑)
# ------------------------------------------------------------
def calculate_fill_rate(crop_img):
    """
    通过图像处理计算当前候选区域内食物有效覆盖像素的比例（0.1 ~ 1.0）
    避免进行高冗余的像素级边缘解析，转而采用低成本的区域宏观统计。
    """
    if crop_img.size == 0:
        return 0.0

    gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 假设餐盘高亮反光或颜色较浅，食物颜色较深（此阈值可根据实际数据集微调）
    _, binary = cv2.threshold(blurred, 180, 255, cv2.THRESH_BINARY_INV)

    active_pixels = cv2.countNonZero(binary)
    total_pixels = crop_img.shape[0] * crop_img.shape[1]

    alpha = active_pixels / total_pixels
    return max(0.1, min(alpha, 1.0))


# ============================================================
# 6. 端到端系统主推断流程
# ============================================================
def main():
    # 6.1 初始化输入
    image_path = "images/dh1/food1.jpg"  # 你的测试图片路径

    if not os.path.exists(image_path):
        print(f"❌ 找不到图片: {image_path}")
        return

    canteen_name = os.path.basename(os.path.dirname(image_path))
    print(f"🍽️ 识别到当前餐盘结构归属: {canteen_name}")

    if canteen_name not in PLATE_CONFIG:
        print("❌ 未定义该食堂的餐盘结构先验！")
        return

    image = cv2.imread(image_path)
    h, w = image.shape[:2]

    results = []
    used_labels = set()  # 用于同一餐盘内的类别去重，防止模型重复预测

    # 6.2 遍历餐盘预设区域（空间解耦降维过程）
    for region_name, x1r, y1r, x2r, y2r in PLATE_CONFIG[canteen_name]:
        x1, y1 = int(x1r * w), int(y1r * h)
        x2, y2 = int(x2r * w), int(y2r * h)

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        # ----------------------------------------------------
        # 步骤 A：区域级特征感知 (调用改进后的 YOLOv8s-cls)
        # ----------------------------------------------------
        crop_resized = cv2.resize(crop, (224, 224))
        pred = model(crop_resized, verbose=False)[0]

        # 类别去重过滤逻辑（优先选取未出现过的高置信度类别）
        selected_label = None
        selected_conf = 0.0

        for idx in pred.probs.top5:
            label = pred.names[idx]
            conf = pred.probs.data[idx].item()
            if label not in used_labels:
                selected_label = label
                selected_conf = conf
                used_labels.add(label)
                break

        # 兜底机制：如果 top5 都在盘子里出现过了，强制取 top1
        if selected_label is None:
            idx = pred.probs.top1
            selected_label = pred.names[idx]
            selected_conf = pred.probs.top1conf.item()

        # ----------------------------------------------------
        # 步骤 B：三维空间重构与体积推导 (对应 4.2.3 节核心逻辑)
        # ----------------------------------------------------
        # B1. 提取区域参照物理底面积 S_phys (cm^2)
        S_phys = PLATE_AREA_CM2[canteen_name].get(region_name, 150.0)

        # B2. 计算区域宏观像素填充率 alpha
        alpha = calculate_fill_rate(crop)

        # B3. 语义高度耦合 h_prior (cm)
        h_prior = FOOD_HEIGHT_PRIOR.get(selected_label, DEFAULT_HEIGHT)

        # B4. 等效体积重构 V_cm3 (cm^3)  => V = S * alpha * h
        volume_cm3 = S_phys * alpha * h_prior

        # ----------------------------------------------------
        # 步骤 C：双重耦合映射算热量 (质量-热量转换)
        # ----------------------------------------------------
        # C1. 提取物理密度先验 rho (g/cm^3)
        density_g_cm3 = FOOD_DENSITY.get(selected_label, DEFAULT_DENSITY)

        # C2. 推导真实物理质量 (g) => M = V * rho
        estimated_mass_g = volume_cm3 * density_g_cm3

        # C3. 热量折算 (kcal)
        kcal_per_100g = FOOD_CALORIES.get(selected_label, DEFAULT_KCAL_PER_100G)
        calories = estimated_mass_g * (kcal_per_100g / 100.0)

        # 保存该区域的评估结果
        results.append({
            "region": region_name,
            "label": selected_label,
            "conf": selected_conf,
            "alpha": alpha,
            "mass": estimated_mass_g,
            "calories": calories,
            "box": (x1, y1, x2, y2)
        })

    # ============================================================
    # 7. 终端报告与图像可视化输出
    # ============================================================
    print("\n" + "=" * 50)
    print(" 📊 端到端智能膳食评估报告 (三维重构机制)")
    print("=" * 50)

    total_calories = 0.0

    for det in results:
        total_calories += det["calories"]

        # 终端打印核心中间变量，方便写论文时截图佐证
        print(f"📍 区域: {det['region'].ljust(15)} | 🍱 识别结果: {det['label']} (置信度: {det['conf']:.2f})")
        print(
            f"   => 填充率(α): {det['alpha']:.2f} | 物理推算质量(M): {det['mass']:>5.1f}g | 能量当量(E): {det['calories']:>5.1f} kcal")
        print("-" * 50)

        # ----------------------------------------------------
        # 图像可视化渲染绘制
        # ----------------------------------------------------
        x1, y1, x2, y2 = det["box"]
        # 画绿框
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 第一行文字：类别 + 置信度
        label_text = f"{det['label']} {det['conf']:.2f}"
        cv2.putText(image, label_text, (x1, max(20, y1 - 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 第二行文字：质量 + 热量 (直观展示转换结果)
        val_text = f"{det['mass']:.0f}g -> {det['calories']:.0f}kcal"
        cv2.putText(image, val_text, (x1, max(45, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    print(f"\n🔥 本餐总摄入热量估算值: {total_calories:.1f} kcal\n")

    # 显示结果
    cv2.imshow("Smart Dietary Assessment System", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
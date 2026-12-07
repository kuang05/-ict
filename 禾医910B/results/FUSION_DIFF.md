# 融合改动的逐混淆对拆解（描述性，不作显著性主张）

## 双 MLP128 替 pn9（今晚最强候选）

- val 0.7940 / test 0.7434（Δ +1.33pp）；权重 {'v7': 0.3, 'dino': 0.3, 'mean_mlp128': 0.1, 'maxv_mlp128': 0.3}
- test 上 修好 **11** 个、弄坏 **5** 个（净 +6）；新增高危漏诊（病→健康）1 个
- 修好的混淆对（前 5）：[('Cherry___healthy → Apple___healthy', 2), ('Apple___Apple_scab → Apple___Cedar_apple_rust', 1), ('Corn___Cercospora_leaf_spot Gray_leaf_spot → Corn___Northern_Leaf_Blight', 1), ('Pepper,_bell___Bacterial_spot → Tomato___Septoria_leaf_spot', 1), ('Pepper,_bell___Bacterial_spot → Pepper,_bell___healthy', 1)]
- 弄坏的混淆对（前 5）：[('Tomato___Early_blight → Tomato___Late_blight', 1), ('Tomato___Late_blight → Potato___Late_blight', 1), ('Tomato___Septoria_leaf_spot → Tomato___Early_blight', 1), ('Tomato___Tomato_mosaic_virus → Tomato___Leaf_Mold', 1), ('Tomato___Tomato_mosaic_virus → Tomato___healthy', 1)]
- 修好样本的真实作物分布：{'Tomato': 4, 'Cherry': 2, 'Pepper,_bell': 2, 'Apple': 1, 'Corn': 1, 'Potato': 1} ｜ 弄坏样本的：{'Tomato': 5}

## MLP256 替 pn9

- val 0.7964 / test 0.7279（Δ -0.22pp）；权重 {'v7': 0.3, 'dino': 0.3, 'mean_mlp256': 0.4}
- test 上 修好 **13** 个、弄坏 **14** 个（净 -1）；新增高危漏诊（病→健康）1 个
- 修好的混淆对（前 5）：[('Tomato___Leaf_Mold → Tomato___Tomato_mosaic_virus', 2), ('Tomato___Tomato_mosaic_virus → Tomato___Leaf_Mold', 2), ('Apple___healthy → Apple___Apple_scab', 1), ('Pepper,_bell___Bacterial_spot → Tomato___Septoria_leaf_spot', 1), ('Pepper,_bell___Bacterial_spot → Tomato___Bacterial_spot', 1)]
- 弄坏的混淆对（前 5）：[('Cherry___healthy → Apple___healthy', 1), ('Corn___Common_rust → Corn___Cercospora_leaf_spot Gray_leaf_spot', 1), ('Corn___Northern_Leaf_Blight → Corn___Common_rust', 1), ('Corn___Northern_Leaf_Blight → Corn___Cercospora_leaf_spot Gray_leaf_spot', 1), ('Potato___Early_blight → Tomato___Early_blight', 1)]
- 修好样本的真实作物分布：{'Tomato': 9, 'Pepper,_bell': 2, 'Apple': 1, 'Potato': 1} ｜ 弄坏样本的：{'Tomato': 9, 'Corn': 3, 'Cherry': 1, 'Potato': 1}

## 加 h_mix@ep1（混合域微调第一版）

- val 0.7888 / test 0.7323（Δ +0.22pp）；权重 {'v7': 0.2, 'dino': 0.3, 'pn9': 0.3, 'h_mix': 0.2}
- test 上 修好 **9** 个、弄坏 **8** 个（净 +1）；新增高危漏诊（病→健康）0 个
- 修好的混淆对（前 5）：[('Apple___healthy → Apple___Apple_scab', 1), ('Pepper,_bell___Bacterial_spot → Tomato___Septoria_leaf_spot', 1), ('Pepper,_bell___Bacterial_spot → Pepper,_bell___healthy', 1), ('Potato___Early_blight → Tomato___Late_blight', 1), ('Tomato___Early_blight → Tomato___Septoria_leaf_spot', 1)]
- 弄坏的混淆对（前 5）：[('Apple___healthy → Apple___Apple_scab', 1), ('Cherry___healthy → Apple___healthy', 1), ('Tomato___Bacterial_spot → Potato___Early_blight', 1), ('Tomato___Bacterial_spot → Tomato___Septoria_leaf_spot', 1), ('Tomato___Bacterial_spot → Tomato___Early_blight', 1)]
- 修好样本的真实作物分布：{'Tomato': 5, 'Pepper,_bell': 2, 'Apple': 1, 'Potato': 1} ｜ 弄坏样本的：{'Tomato': 6, 'Apple': 1, 'Cherry': 1}

## 加质心（零参数、误差不同源）

- val 0.7847 / test 0.7323（Δ +0.22pp）；权重 {'v7': 0.3, 'dino': 0.3, 'pn9': 0.3, 'centroid': 0.1}
- test 上 修好 **6** 个、弄坏 **5** 个（净 +1）；新增高危漏诊（病→健康）1 个
- 修好的混淆对（前 5）：[('Corn___Cercospora_leaf_spot Gray_leaf_spot → Corn___Northern_Leaf_Blight', 1), ('Tomato___Septoria_leaf_spot → Tomato___Bacterial_spot', 1), ('Tomato___Tomato_Yellow_Leaf_Curl_Virus → Tomato___healthy', 1), ('Tomato___Tomato_mosaic_virus → Tomato___Leaf_Mold', 1), ('Tomato___Tomato_mosaic_virus → Blueberry___healthy', 1)]
- 弄坏的混淆对（前 5）：[('Cherry___healthy → Apple___healthy', 1), ('Corn___Northern_Leaf_Blight → Corn___Common_rust', 1), ('Tomato___Leaf_Mold → Tomato___Early_blight', 1), ('Tomato___Tomato_mosaic_virus → Tomato___Leaf_Mold', 1), ('Tomato___Tomato_mosaic_virus → Tomato___healthy', 1)]
- 修好样本的真实作物分布：{'Tomato': 5, 'Corn': 1} ｜ 弄坏样本的：{'Tomato': 3, 'Cherry': 1, 'Corn': 1}

## val 与 test 的一致性（Jaccard，越高越像真机制）

- 双 MLP128 替 pn9（今晚最强候选）：Jaccard 0.67；只在 test 修好的作物 []；只在 val 修好的 ['Blueberry', 'Peach', 'Squash']
- MLP256 替 pn9：Jaccard 0.40；只在 test 修好的作物 []；只在 val 修好的 ['Blueberry', 'Cherry', 'Corn', 'Peach', 'Squash', 'Strawberry']
- 加 h_mix@ep1（混合域微调第一版）：Jaccard 0.50；只在 test 修好的作物 []；只在 val 修好的 ['Blueberry', 'Corn', 'Peach', 'Squash']
- 加质心（零参数、误差不同源）：Jaccard 0.11；只在 test 修好的作物 ['Corn']；只在 val 修好的 ['Apple', 'Blueberry', 'Cherry', 'Peach', 'Pepper,_bell', 'Potato', 'Squash']

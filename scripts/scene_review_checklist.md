# 数据场景人工验收清单

每个公开数据源至少抽查 50 张图，按下面规则记录是否进入训练集。

## 保留

- 水面主体占画面主要区域。
- 近岸海面、港湾、水道、河湖、浅水水面。
- 漂浮垃圾、漂浮物、船只、浮标、人员等水面目标。
- 空水面或干净水面，可作为背景样本。

## 排除

- 干沙海滩或陆地垃圾为主。
- 街景、道路、室内、码头陆地区域为主。
- 深海水下、ROV、潜水视角。
- 声呐图、卫星遥感图、热成像图。
- 分辨率极低、严重模糊、无法识别水面场景的图片。

## 建议记录字段

```csv
source,image_path,decision,reason,reviewer
haida,raw/haida/example.jpg,keep,water-dominant nearshore scene,
haida,raw/haida/beach_example.jpg,drop,dry beach sand,
```

# API_visual - Ring AllReduce 可视化演示

CANN API 算子可视化演示项目，展示华为昇腾 Ring AllReduce 算法的执行过程。

## 🌐 在线演示

**GitHub Pages**: https://yinyucheng0601.github.io/API_visual/ring_allreduce_light.html

或者直接在浏览器中打开 `ring_allreduce_light.html` 文件。

## 📖 使用说明

### 界面布局

- **左侧上**: API 参考文档面板 - 显示当前步骤使用的 CANN API 详细说明
- **左侧下**: Ascend C Kernel 代码面板 - 展示对应的核函数实现代码
- **右侧**: 可视化画布 - 展示 Ring AllReduce 的数据流动过程

### 操作方式

1. **步骤导航**: 使用底部的 "上一步"/"下一步" 按钮切换不同阶段
2. **自动播放**: 点击 "自动播放" 按钮自动循环演示整个流程
3. **键盘控制**: 
   - `←` / `→` 方向键切换步骤
   - `空格键` 播放/暂停
4. **鼠标悬停**: 悬停在卡片上查看详细说明提示

### 演示流程

整个 Ring AllReduce 过程分为 6 个步骤：

| 步骤 | 阶段 | API | 说明 |
|------|------|-----|------|
| 0 | PARTITION | DataCopy | 输入切分为分片0~3 |
| 1 | REDUCE-SCATTER | ReduceScatter | 同编号分片汇聚到负责GPU |
| 2 | REDUCE-SCATTER | ReduceScatter | 每卡产出一个归并结果 R_i |
| 3 | PHASE SYNC | SyncAll | 同步屏障保证阶段一致 |
| 4 | ALL-GATHER | AllGather | 交换 R0~R3 并补齐完整结果 |
| 5 | ALLREDUCE DONE | DataCopy | 每张GPU都持有完整 R0~R3 |

### 颜色图例

- 🟢 **分片0** (青色) - 来源 A 的分片
- 🔵 **分片1** (蓝色) - 来源 B 的分片  
- 🟣 **分片2** (紫色) - 来源 C 的分片
- 🟡 **分片3** (黄色) - 来源 D 的分片

**注意**: 颜色仅表示分片编号，不表示 GPU 身份。

## 📁 文件说明

| 文件 | 说明 |
|------|------|
| `ring_allreduce_light.html` | 主页面结构 |
| `ring_allreduce_light.css` | 样式表 |
| `ring_allreduce_light.js` | 核心逻辑代码 |

## 🔧 本地运行

```bash
# 方式1: 使用 Python 内置 HTTP 服务器
python3 -m http.server 8000
# 然后访问 http://localhost:8000/ring_allreduce_light.html

# 方式2: 直接在浏览器中打开 HTML 文件
open ring_allreduce_light.html
```

## 📚 相关技术

- **CANN** (Compute Architecture for Neural Networks) - 华为昇腾 AI 计算架构
- **Ascend C** - 面向昇腾 AI 处理器的 C/C++ 编程语言
- **Ring AllReduce** - 分布式训练中的经典通信算法

## 📝 License

MIT License

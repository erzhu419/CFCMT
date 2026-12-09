# COMMTR（*Communications in Transportation Research*, ISSN 2097-5023）投稿提交说明与全套材料清单

> **投稿系统**：ScholarOne Manuscripts (`https://mc03.manuscriptcentral.com/commtr`)  
> **数据仓储（强制）**：ETS-Data (`https://ets-data.sciopen.com`)  
> **期刊主页与指南**：`https://www.sciopen.com/journal/join_journal/submission_guidelines?id=1498119308628897794&issn=2097-5023`  
> **稿件类型**：Research Article（单盲审稿，2026–2027 年 10 页以内免 APC；超过 10 页强制收 USD 150/页超页费）

---

## 1. 一览：已严格按 COMMTR 要求准备好的全套投稿文件

所有文件均已保存在本地 `paper/COMMTR_Submission_20261209/` 及 `jtl311linux:/data/shared/CFCMT/paper/COMMTR_Submission_20261209/`：

| 编号 | 文件路径（相对 `COMMTR_Submission_20261209/`） | ScholarOne 对应上传栏位 | 规格与自检结果 |
|---|---|---|---|
| **1** | `01_Manuscript/COMMTR_Manuscript_CFCMT_LQ.docx` | **Main Document (Microsoft Word)** *(必传)* | 基于官方 `COMMTR_Manuscript Template.docx` 制作：**严格 10 页（0 超页费）**、6,633 正文词（≤ 7,000）、230 词摘要（≤ 250）、6 个小写关键词、8 个主图表（5 图 + 3 表 ≤ 8）、十进制标题、原生 Word OMML 编号公式（Eq. (1)–(17)）、Author-Year 规范引文与 41/41 字母排序参考文献、含全部 6 项强制文末声明与 4 位作者简介 |
| **1b** | `01_Manuscript/COMMTR_Manuscript_CFCMT_LQ_Preview.pdf` | *(仅供本地核对排版；若系统需要也可作为辅助预览)* | Microsoft Word 原生导出 10 页 PDF，已逐页视觉审校 |
| **2** | `01_Manuscript/figures/Fig1.tif` ～ `Fig5.tif` | **Figure** *(必传独立高清原图)* | 全部严格 **600 dpi LZW 压缩 TIFF**，物理宽度 12.31–15.57 cm（全部 < 16 cm），Times New Roman 9 pt（无加粗无斜体），白底、句首大写、坐标轴单位带括号 |
| **3** | `02_Graphical_Abstract/Graphical_Abstract_COMMTR.tif`（及 `.jpg` / `.pdf`） | **Graphical Abstract** *(必传独立文件)* | 严格推荐分辨率 **2656 × 1062 px**（26 cm × 10 cm 横版），直观概括问题、CFCMT-LQ 三机理因果架构与 5,520 cells 核心结果 |
| **4** | `03_ESM/COMMTR_ESM_CFCMT_LQ.pdf` | **Electronic Supplementary Material (ESM)** *(单文件 PDF)* | 6 页规范 PDF（0 LaTeX 错误/警告），完整包含 Appendix S1（Theorems 1–3 完整证明）、Algorithm S1、Tables S1–S5（含完整 48 特征 + 5 剔除几何特征明细表）及 Fig. S1（零科学内容删减，同时确保正文稳控 10 页内） |
| **5** | `04_Replication_Package/Replication_Explanatory_File_COMMTR.docx` | **Replication Package Explanatory File / Supplemental File for Data Editor** *(初投必传)* | 基于官方 `ETS-Data` Word 模板（保留官方 Logo 与结构），逐项填齐 Access、Data、Code、Simulation (SUMO 1.22.0)、Experiment Design 与一步复现映射 |
| **6** | `04_Replication_Package/CFCMT_LQ_COMMTR_Replication_Package.zip` | **Supplementary / Replication Package** 或上传 GitHub / ETS-Data | 轻量全自包含复现包（代码 + 25/25 单元测试 + 14 个 SUMO 1.22.0 完整路网 + 33 份封存 JSON/MD 账本 + 一键复现全部图表脚本，实测 `< 10 s` 跑通） |
| **6b** | `jtl311linux:/data/shared/CFCMT/ETS_Data_Full_Package_20261209/CFCMT_LQ_ETS_Data_Full_Archive_20261209.zip` | **上传至 ETS-Data (`https://ets-data.sciopen.com`)** | 全量归档包：在轻量包基础上额外包含全部 **29 个 `.npz` 原始数据集**与 **128 个 `.pkl` 训练模型**，上传 ETS-Data 后立即可获永久 DOI 与 CSTR |
| **7** | `05_Submission_Guide/Cover_Letter_COMMTR.docx` | **Cover Letter** *(必传)* | 致主编 Xiaobo Qu 与 Xiaopeng (Shaw) Li，覆盖原创性、范围契合、核心贡献、Section 8 生成式 AI 透明声明、数据与代码政策承诺、10 页超页费知情声明及推荐审稿人占位表 |

---

## 2. 点击 Submit 前仅需作者手动补填的 4 处个人信息（约 3 分钟）

以下 4 项涉及个人简历/隐私或系统动态分配 ID，均已用 `[TODO: ...]` 清晰标注，提交前用 Word 打开补填即可：

1. **Cover Letter 中的推荐审稿人（`Cover_Letter_COMMTR.docx` 第 3 节）**
   - 模板要求提供 4–5 位潜在独立审稿人的姓名、单位、邮箱及专长（ScholarOne 系统内也需同步填写）。
2. **正文末尾作者简介与头像（`COMMTR_Manuscript_CFCMT_LQ.docx` 第 10 页 `Author biography`）**
   - 补填 4 位作者（Yifan Zhang、Haoming Li、Liang Zheng、Qifan Zhang）的学位/毕业院校/年份；若初投暂不放照片可留待录用前补齐（按官方模板要求，最晚须在 Provisional Acceptance 后 7 日内提供全部作者证件照）。
3. **ETS-Data 上传与 DOI 回填（推荐在初投前或录用前完成）**
   - 登录 **`https://ets-data.sciopen.com`**，上传 `CFCMT_LQ_ETS_Data_Full_Archive_20261209.zip`（或轻量包），系统将立即生成永久 DOI（格式 `https://doi.org/10.26599/ETSD.2026.xxxxxxx`）。
   - 将真实 DOI 替换回以下三处的占位符 `https://doi.org/10.26599/ETSD.XXXX.XXXXXXX`：
     - `COMMTR_Manuscript_CFCMT_LQ.docx` → `Replication and data sharing` 段（注意保持总词数 ≤ 100 词）
     - `Replication_Explanatory_File_COMMTR.docx` → `Replication package access` 段
     - `Cover_Letter_COMMTR.docx` → 第 2 节数据政策说明
   - *(注：初投阶段 GitHub 公开链接已可满足初审与数据编辑核查，若计划先拿到 Manuscript ID 再上传 ETS-Data，可先保留占位符，等系统分配 Manuscript ID 后填入 `Replication_Explanatory_File_COMMTR.docx` 再上传 ETS-Data。)*
4. **确认生成式 AI 声明措辞**
   - `COMMTR_Manuscript_CFCMT_LQ.docx` 与 `Cover_Letter_COMMTR.docx` 均已按 COMMTR Section 8 官方模板写好标准声明（仅用于英文润色与排版核验，未生成/篡改任何数据），提交前请通讯作者确认即可。

---

## 3. ScholarOne 系统逐步提交流程 (`https://mc03.manuscriptcentral.com/commtr`)

1. **Step 1 (Type, Title, & Abstract)**：
   - Article Type 选 **`Research Article`**
   - Title 直接复制 `COMMTR_Manuscript_CFCMT_LQ.docx` 的句首大写标题：
     `Causal-factored latent queue transfer for zero-shot cross-city traffic signal control under sparse connected-vehicle observation`
   - Abstract 复制 230 词摘要（严格 ≤ 250 词）
2. **Step 2 (Attributes / Keywords)**：
   - 逐条填入 6 个小写规范关键词：
     `traffic signal control` / `connected vehicle (CV)` / `causal transfer learning` / `latent queue estimation` / `max-pressure control` / `zero-shot cross-city generalization`
3. **Step 3 (Authors & Institutions)**：
   - 按顺序录入 `Yifan Zhang`（CSU，标 co-first）、`Haoming Li`（SJTU，标 co-first）、`Liang Zheng`（CSU，标 **Corresponding Author**，`zhengliang@csu.edu.cn`）、`Qifan Zhang`（Monash University Malaysia）
   - 同步填写 3 项基金资助信息（NSFC `72371251`、湖南省杰青 `2024JJ2080`、湖南省重点研发 `2024JK2007`）
4. **Step 4 (Reviewers)**：填入 4–5 位推荐审稿人（与 Cover Letter 一致）
5. **Step 5 (Details & Comments)**：
   - 上传 `Cover_Letter_COMMTR.docx`（或直接粘贴文字并上传文件）
   - 勾选原创性、利益冲突声明、数据代码披露政策及 2026–2027 超页费政策确认项
6. **Step 6 (File Upload)**：
   - **Main Document**：上传 `01_Manuscript/COMMTR_Manuscript_CFCMT_LQ.docx`
   - **Graphical Abstract**：上传 `02_Graphical_Abstract/Graphical_Abstract_COMMTR.tif`（或 `.jpg`）
   - **Figures**：上传 `01_Manuscript/figures/Fig1.tif` ～ `Fig5.tif`（5 个 600-dpi 原图）
   - **Supplemental File for Review / ESM**：上传 `03_ESM/COMMTR_ESM_CFCMT_LQ.pdf`
   - **Replication Explanatory File / Data Statement**：上传 `04_Replication_Package/Replication_Explanatory_File_COMMTR.docx`
   - *(可选同时附件)*：`04_Replication_Package/CFCMT_LQ_COMMTR_Replication_Package.zip`
7. **Step 7 (Review & Submit)**：检查系统生成的 Proof PDF（确认公式、图 1–5、表 1–3 与 10 页分页均正常）→ 点击 **Submit**！

---

## 4. 提前须知：Provisional Acceptance（预录用）后 7 天内需补交的宣传与归档材料

根据官方模板末页（`ARTICLE TYPE REQUIREMENTS`），Research Article 收到预录用通知后 **7 天内** 需邮件发送至编辑部（`liuyu@tup.tsinghua.edu.cn`; `yll100@tsinghua.edu.cn`; `commtr_e@mail.tsinghua.edu.cn`）：
1. 终版 Word 稿件（含全部作者高清照片、简历与已激活的 ETS-Data 永久 DOI）
2. 中英文新闻通稿（英文面向 EurekAlert!，中文面向微信公众号）
3. 最长 2 分钟的 MP4 简介视频（Summary Video）
4. 50 位相关领域知名学者推荐名单（Scholar List）
5. ETS-Data 最终 DOI 确认回执（系统上传后即时分配）

---

## 5. COMMTR 初审硬性合规自检表（防 Reject without review）

- [x] Microsoft Word `.docx` 格式，严格套用官方 `COMMTR_Manuscript Template.docx`（保留 `Commun Transp Res` 刊头、第 1 页单位脚注、CC BY 4.0 许可与清华出版社/SciOpen 徽标）
- [x] 正文严格控制在 **10 页**（2026–2027 年免 APC 且 **0 超页费**），**6,633 词**（≤ 7,000 词），**8 个主图表**（5 图 + 3 表 ≤ 8）
- [x] 摘要 **230 词**（≤ 250 词），独立完整无未定义缩写、无文献引用
- [x] 关键词 6 个，全小写规范格式且缩写附全称
- [x] 十进制节标题、子标题句首大写；公式为原生可编辑 Word OMML 并以 `Eq. (1)`–`Eq. (17)` 顺序引用
- [x] 图表严格顺序编号 `Fig. 1`–`Fig. 5` 与 `Table 1`–`Table 3`；独立 600-dpi `.tif` 原图宽度全部 < 16 cm、Times New Roman、白底无边框底色
- [x] 全文 100% COMMTR Author-Year 规范引文（含 `2019a/b`、`2024a/b` 消歧与多文献按首字母分号排序）+ 41/41 字母排序参考文献
- [x] 含全部强制文末声明：`Author contributions` (CRediT)、`Replication and data sharing`（65 词 ≤ 100 词，位于 Acknowledgements 之前）、`Acknowledgements`、`Declaration of competing interest`、`Declaration of generative AI...`、`Electronic Supplementary Material (ESM)`、`Author biography`
- [x] 配套强制独立 **Graphical Abstract**（2656 × 1062 px）、单文件 **ESM PDF**、官方 **ETS-Data Replication Explanatory File (.docx)**、实测跑通的自包含复现包（25/25 单元测试 + `< 10 s` 一键复现全部图表 + 14 个 SUMO 1.22.0 路网）及完整 **Cover Letter (.docx)**

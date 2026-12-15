# Thinking Reed

[博客](https://thinkingreed.rotch.workers.dev/) · [RSS](https://thinkingreed.rotch.workers.dev/rss.xml) · [数学写作规范](数学写作规范.md)

用 Node.js 将 Markdown 生成静态网站。管理界面在本机运行，公网只部署 `dist/`。支持专栏排序、标签、标题搜索、KaTeX 公式、代码高亮和明暗主题。

## 本地运行

安装 Node.js（建议 22 或 24）和 Git。在仓库根目录执行以下命令。

```sh
npm ci
npm run dev
```

打开 [本地首页](http://localhost:4321/) 或 [管理页](http://localhost:4321/manage)。Windows 下也可双击 `文章管理.cmd`，它会启动或复用服务并打开管理页。使用期间保留运行服务的窗口。

## 导入和修改

每篇文章使用独立目录。以 `papers/DL_001/` 为例，`main.md` 存正文，`config.yaml` 存元数据，`src/` 存配图和封面。目录名决定文章链接，改名会改变网址。正文图片使用相对路径，如 `![说明](src/example.png)`。

1. 在管理页选择 Markdown 和可选的图片目录，填写管理编号并保存。也可以手动放入文章目录，首次读取时自动生成缺失配置。
2. 更新时先选中已有文章，再选择替换正文或更新配图，最后点击「保存更改」。原有配置沿用，同路径图片会被覆盖，其他图片保留。
3. 在专栏管理中调整顺序。篇末导航按专栏顺序生成。搜索仅匹配文章名和专栏名。
4. 草稿可在本地预览，线上网页、订阅源和站点地图均不收录草稿。公开仓库中的草稿文件仍可被读取。

## 配置及构建

在 `site.yaml` 中配置站点名称、URL、作者、个人面板、分页和 `mathMacros`。自定义 KaTeX 命令建议使用 YAML 单引号，例如 `'\R': '\mathbb{R}'`。使用 `$...$` 和 `$$...$$` 标记公式。代码围栏后可标注语言。

`npm run build` 生成 `dist/`，包括站点地图、RSS、robots.txt、404 页和芦苇图标。构建时为合适的 PNG 和 JPEG 生成更小的 WebP 副本，源文件不变。正文图片按需加载，点击可看原图，滚轮或按钮缩放，拖动平移，Esc 关闭。

## 发布

先保存修改，然后点「发布更新」。管理服务运行构建，提交并推送至 GitHub 的 `main` 分支。提交名使用北京时间，按变更类型附加 `UpdatePaper`、`UpdateConfig` 或 `UpdateSite`。Cloudflare Workers 自动部署后，管理服务核对公网 `version.txt` 和本地提交号。等待超时可到 Cloudflare 查看构建日志。

复用源码时请修改 `site.yaml` 中的个人信息和 URL、`publish.js` 的目标仓库、Git 的 origin 和 `wrangler.jsonc` 中的项目名。在 Workers Builds 中连接自己的仓库，构建命令使用 `npm run build`，部署命令使用 `npx wrangler deploy`。本地 Git 需要仓库写权限。请勿将访问令牌写入仓库。

## 许可

网站程序、作者编写的代码片段和文章附带的原创代码采用 [MITNC-1.0](LICENSE)。全部新旧文章正文、原创插图和封面采用 [BY-NC-SA-NOCLAUDE-1.0](CONTENT-LICENSE.md)。两项许可均排除 Anthropic 及其相关系统。个人资料不在授权范围内，第三方内容和依赖遵循各自许可。

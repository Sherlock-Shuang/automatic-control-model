# 部署课程助教

## 学生端和教师端分别部署到 Vercel

两个网页分别由 Vercel CDN 提供。课堂打开多久与后台计算实例的运行时长无关。学生提问、查教材，或教师上传作业时，网页向同域的 `/course-entry` 申请连接。中央项目验证课程密码，唤醒计算实例并发放仅限当前角色和域名使用的短期凭据。上传和流式回答直接连接计算实例。教材、作业原件、评阅报告与已保存的对话保存在私有 Drive。

1. 按下一节配置中央项目的 Drive、快照、角色密码和模型密钥。生成程序包，执行构建。
2. 在仓库根目录分别执行 `python deploy/native/prepare_web.py student` 和 `python deploy/native/prepare_web.py teacher`。将输出的两个目录分别发布到各自的 Vercel 项目。更换中央项目域名时，将准备脚本中的 `CENTRAL` 指向新的 HTTPS 地址。
3. 在中央项目 Production 环境中设置 `COURSE_NATIVE_STUDENT_ORIGIN` 和 `COURSE_NATIVE_TEACHER_ORIGIN`，值为两端各自正式域名的完整 HTTPS 来源，末尾不带斜杠。重新发布中央项目，分别从两个正式入口验证密码、查询和上传。
4. 将中央项目的 `COURSE_STUDENT_ORIGIN` 和 `COURSE_TEACHER_ORIGIN` 设为对应的正式网页来源，再发布一次。已分发的 `/student` 和 `/teacher` 链接会转到各自网页，同时保留对话或课堂参数。

小范围试用可以给学生和教师分别发一条免密码邀请。在已绑定中央项目的机器运行 `python deploy/sandbox/configure_trial.py --cli <Vercel CLI 路径> --scope <团队> --project <中央项目名>`，再发布中央项目和两端网页。脚本把两枚不同的随机邀请码存入 Vercel 的 Production 机密配置，本机副本仅存于已忽略的 `output/deploy-private/`。发给试用者的完整地址为对应角色网页的 `/#invite=<该角色的邀请码>`。浏览器首次打开时自动兑换，随后地址栏会隐藏邀请码。在同一浏览器中，试用会话可保留 30 天，原有密码模式为 10 小时。教师链接可查看该课程的作业和成绩，请单独发给教师。

最后一次操作结束约 5 分钟后，后台会检查能否休眠。流式回答、文件上传、正在运行和排队的批改都会让后台继续运行。学生或老师下次操作时会自动唤醒。Vercel Hobby 的单次实例时限和账户额度仍然适用。

中央项目在实例启动时向 `course-idle` 队列预约一次检查。检查只读取该次运行的状态，有人使用时再约下一次。延迟送达的旧消息无法启动实例，也无法停止后续的新实例。

计算实例从同一份依赖快照启动。发布包在唤醒时装载，实例停止时自动释放临时系统盘。课程数据一直写入独立的 Drive。

### 整班作业的后台批改

教师选中本次作业，一次上传全班答卷，页面在所有原件写入私有盘且 Vercel Queues 确认收件后提示可以关闭。再次选择该作业，可查看批次和逐份处理状态、重试失败项、下载作业成绩表。

中央项目的 `api/grading-dispatch.js` 验证教师会话和上传清单，再提交到 `course-grading` 队列。Vercel 按 `vercel.json` 中的触发器调用 `api/queues/grading.js`，消费者唤醒课程实例，一次认领一份答卷。原件、批次与成绩保存在课程 Drive；队列中只保存批次标识、轮次和操作。后台写入评阅报告后才推进进度。重投或实例重启时，已有报告和教师复核分数沿用原记录。

队列由中央 Vercel 项目的身份访问，沿用现有 Drive 和模型配置。更新中央项目时，宜等正在批改的批次结束再切换程序版本，使旧消费者及时释放读写盘。可在项目的 Queues 和运行日志里查看投递与重试记录。

## 配置 Vercel 计算实例与持久盘

Sandbox 运行 FastAPI，也保留旧版 Streamlit 客户端。公开的 8080 端口由 Caddy 转发。独立网页使用 FastAPI；直接打开旧版 Streamlit 界面时，浏览器与同一实例保持长连接，实例到期后要重新进入。

要留住某一次讨论，从学生侧栏「保存这条对话的链接」复制。教师在课堂反馈里展开「保存教师管理链接」可回到同一节课。两个链接都经过正式域名，实例重启后仍可打开。课堂码可以发给学生，教师管理链接由教师自己保存。

1. 在仓库根目录执行 `python deploy/sandbox/pack_course.py`。它把允许发布的程序打进 `deploy/vercel/private/course-code.tar.gz`。只有入口函数可以读取代码包；公开输出目录是 `deploy/vercel/public`。
2. 在目标 Vercel 项目的同一地区创建一个读写 Drive 和一份依赖快照。在独立的 Ubuntu Sandbox 按仓库路径放置 `deploy/sandbox/install.sh`、根目录的 requirements 和 constraints 文件及前后端 requirements，执行 `sudo bash deploy/sandbox/install.sh` 后保存快照。该步骤只需要依赖清单。在课程 Drive 上另行安装获准使用的资料及检索、转写模型。
3. 在项目 Production 环境配置下列值。Vercel 入口通过项目 OIDC 操作 Sandbox。两个课程账号分别叫 `student`、`teacher`，密码用独立的 bcrypt 哈希。采用 Sandbox 时请将 `COURSE_ORIGIN` 留空。

| 变量 | 用途 |
| --- | --- |
| `COURSE_SANDBOX_ENABLED` | 设为 `1` 启用按需运行 |
| `COURSE_SANDBOX_REGION` | Drive 和依赖快照所在地区 |
| `COURSE_SANDBOX_DRIVE` | Drive 名称，可在 Vercel Drives 中查看 |
| `COURSE_SANDBOX_SNAPSHOT` | 安装依赖后生成的快照 ID |
| `COURSE_STUDENT_PASSWORD_HASH`、`COURSE_TEACHER_PASSWORD_HASH` | 两个角色各自的 bcrypt 哈希 |
| `OPENAI_API_KEY` 或 `DASHSCOPE_API_KEY`，以及 `OPENAI_BASE_URL`、`LOGIC_MODEL`、`VISION_MODEL` | 已获授权的问答与识图模型服务配置。只做课程资料摘答可设 `COURSE_ANSWER_MODE=local` |

4. 从 `deploy/vercel` 执行 `npm ci` 和 `npm run build`。部署时使用该目录和 Node.js 24；程序包在发布前本地生成。Production 开启后，分别用两个角色验证问答、课堂反馈和成绩下载。在 Vercel Functions 日志中查找 `Course entry`，可看到失败阶段。

一个 Drive 同时只允许一个读写实例。更新程序、依赖或凭据后，入口使用新版本的 Sandbox。安排在课间切换，待旧会话自然结束或管理员将其停止，再访问入口。入口返回 503 时，响应头 `X-Course-Status` 指明检查位置：`sandbox-settings` 是环境变量，`course-bundle` 是程序包，`sandbox-open` 是快照、Drive、OIDC 或配额，`sandbox-mount-or-ports` 是挂载和端口，`sandbox-launch` 是程序启动，`sandbox-health` 是两端的鉴权健康检查。预览环境默认关闭按需启动。

有关开放端口、会话时限和持久盘的细节，见 [Sandbox 官方说明](https://vercel.com/sandbox)、[Drive 挂载与读写规则](https://vercel.com/docs/drives)。

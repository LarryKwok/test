# 地端 Agent

單一檔案、只用 Python 標準函式庫（3.9 以上）的 agent。模型由本機的 Ollama、llama-server 或 LM Studio 提供。

## 開始使用

硬體參考：Muse Glimmer 1.5 30B 的 4-bit 版約需 24 GB VRAM 的顯示卡，或 32 GB 記憶體的 Mac。

1. 安裝 [Ollama](https://ollama.com)，下載模型：

   ```
   ollama pull muse-glimmer-1.5:30b
   ```

2. 把 Ollama 的 context 調大。預設值可能太小，agent 會忘記前面的步驟。先完全關閉 Ollama，再設定 `OLLAMA_CONTEXT_LENGTH=32768` 後啟動；記憶體不足就調低。

   ```
   OLLAMA_CONTEXT_LENGTH=32768 ollama serve        # macOS / Linux
   $env:OLLAMA_CONTEXT_LENGTH=32768; ollama serve  # Windows PowerShell
   ```

3. 另開一個終端機執行：

   ```
   python agent.py
   python agent.py "建立 hello.py，印出前 10 個質數，執行並確認結果"
   ```

硬體不夠時，用 `--model` 換成較小、支援 tool calling 的模型。其他伺服器用 `--base-url`，例如 `http://localhost:8080/v1`。

## 安全

- 讀寫檔案的工具限制在 `workspace/` 內。
- `write_file` 與 `run_command` 每次都要你按 `y`。
- **`run_command` 沒有沙箱**：核准後，指令擁有你帳號的全部權限。請看清楚再按，最好用獨立的系統帳號或虛擬機執行。
- 預設拒絕連到非本機的模型伺服器。

## 實驗紀錄

每次執行會在 `traces/` 產生 JSONL，記錄任務、模型回應、耗時、token 用量、工具呼叫與核准結果。內容可能含私人資料，已排除在 git 之外。

## 測試

```
pip install pytest
pytest
```

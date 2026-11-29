# VoiceType 🎙️

> **Ditado por voz 100% offline e leve para Windows com motor C++ (`whisper.cpp`) — sem GPU, sem nuvem e sem mensalidade.**

[🇺🇸 Read in English](README.md)

![VoiceType Demo](demo.gif)

## Por que usar o VoiceType?

- **100% Privado e Offline:** Sua voz nunca sai do computador. Perfeito para trabalho corporativo, anotações confidenciais, código e escrita.
- **Sem placa de vídeo (GPU):** Roda direto na CPU usando o motor C++ `whisper.cpp` com modelos quantizados (`~450 MB` de RAM com `small-q8_0`).
- **Auto-Paste (`Ctrl+V` automático):** Aperte **`Alt + Q`** (ou clique no microfone flutuante), fale, aperte de novo e o texto já é colado onde o cursor estiver piscando — sem roubar o foco da janela.
- **Avisos sonoros:** Toques sutis ao iniciar a gravação e ao finalizar a transcrição.
- **Vocabulário e correção automática:** Configure `initial_prompt` e `replacements` no `config.json` para acertar termos técnicos e palavras em inglês.

---

## Como usar

1. Baixe o `VoiceType.exe` na aba **Releases** (ou rode a partir do código-fonte com Python 3.10+).
2. Coloque o arquivo do modelo GGML dentro da pasta `models/` (ex.: `ggml-small-q8_0.bin` ou `ggml-large-v3-turbo-q5_0.bin`).
3. Abra o **`VoiceType.exe`**:
   - **`Alt + Q`** (ou clique no botão flutuante): inicia/para a gravação.
   - **Ícone na bandeja (perto do relógio):** ativa/desativa Auto-Paste, som de aviso, botão flutuante e troca o modelo.

---

## Modelos recomendados (`models/`)

| Arquivo | Disco | RAM aprox. | Velocidade (CPU) | Indicação |
|---|---:|---:|---|---|
| `ggml-base-q8_0.bin` | ~78 MB | ~250 MB | Ultra rápido (~1s) | PCs mais modestos |
| `ggml-small-q8_0.bin` | ~252 MB | ~450 MB | Rápido (~2–3s) | Melhor equilíbrio diário |
| `ggml-large-v3-turbo-q5_0.bin` | ~574 MB | ~900 MB | Moderado (~4–7s) | Máxima precisão (PT-BR + inglês) |

---

## Apoie o projeto ☕

O **VoiceType** é gratuito e de código aberto (Licença MIT). Se ele economiza seu tempo no dia a dia, considere fazer uma doação de qualquer valor:

- **Pix (Brasil — LivePix):** [https://livepix.gg/rodverruck](https://livepix.gg/rodverruck)
- **Ko-fi (Internacional / Dólar):** [https://ko-fi.com/rodrigoverruck](https://ko-fi.com/rodrigoverruck)

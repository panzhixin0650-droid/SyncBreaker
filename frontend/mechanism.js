// Generated from archived results: results/{spectra,attention_meta,portrait-pareto-comparison}.json
// and results/PURIFICATION_AND_ABLATION_SUMMARY.md (8-purifier table, CelebA-HQ + LibriSpeech).
window.MECHANISM = {
  "energy": {
    "caf_direct": {
      "below4k": 58.5,
      "above4k": 41.5,
      "total": 100.0
    },
    "caf_resampled": {
      "below4k": 55.05,
      "above4k": 0.15,
      "total": 55.2
    },
    "dual_direct": {
      "below4k": 81.8,
      "above4k": 18.2,
      "total": 100.0
    },
    "dual_resampled": {
      "below4k": 76.22,
      "above4k": 0.18,
      "total": 76.4
    }
  },
  "highShare": {
    "caf_direct": 41.5,
    "caf_resampled": 0.15
  },
  "attention": {
    "stages": [
      {
        "key": "t850_down_0_lip",
        "t": 850
      },
      {
        "key": "t550_mid_0_lip",
        "t": 550
      },
      {
        "key": "t250_up_2_lip",
        "t": 250
      },
      {
        "key": "t50_up_3_lip",
        "t": 50
      }
    ],
    "relative": {
      "caf_direct": [
        56.1,
        68.7,
        85.7,
        77.8
      ],
      "caf_resampled": [
        90.9,
        95.3,
        97.1,
        95.6
      ],
      "dual_resampled": [
        61.9,
        73.3,
        86.0,
        79.4
      ]
    }
  },
  "portraitTradeoff": {
    "celeb": {
      "main": {
        "i_ssim": 0.6000017241134918,
        "i_psnr": 28.07545422494434,
        "fid": 224.37168395978796
      },
      "smallerStep": {
        "i_ssim": 0.6523236738319409,
        "i_psnr": 29.001945455594264,
        "fid": 205.49229457645373
      },
      "aligned": {
        "i_ssim": 0.7383588099479675,
        "i_psnr": 30.191481105380454,
        "fid": 230.677004056673
      },
      "decoupled": {
        "i_ssim": 0.7193935120105743,
        "i_psnr": 29.73992509083548,
        "fid": 221.52250448745002
      },
      "final16": {
        "i_ssim": 0.7194741880893707,
        "i_psnr": 29.739940804412445,
        "fid": 223.69557277406048,
        "sync": 0.827197036743164,
        "pesq": 2.9941190576553343
      },
      "improvedPortraits": 50,
      "n": 50
    },
    "hdtf": {
      "main": {
        "i_ssim": 0.5401126927903237,
        "i_psnr": 28.12830224684792,
        "fid": 306.1382744614244
      },
      "smallerStep": {
        "i_ssim": 0.6020303022244082,
        "i_psnr": 29.18748742073348,
        "fid": 295.5067582819894
      },
      "aligned": {
        "i_ssim": 0.7257188248634339,
        "i_psnr": 30.196694155533258,
        "fid": 309.92742831556257
      },
      "decoupled": {
        "i_ssim": 0.7066360008716583,
        "i_psnr": 29.748036857815514,
        "fid": 303.6562174031869
      },
      "final16": {
        "i_ssim": 0.7066217648983002,
        "i_psnr": 29.747511682617837,
        "fid": 308.21324889661986,
        "sync": 0.8964665985107422,
        "pesq": 2.9315878677368166
      },
      "improvedPortraits": 50,
      "n": 50
    }
  },
  "halloFix": {
    "affected": 36,
    "total": 50,
    "ssimBefore": 0.507134425174445,
    "ssimAfter": 0.579596859175298,
    "maskUnder10Before": 36,
    "maskUnder10After": 0
  },
  "purifiers": {
    "rows": [
      {
        "name": "JPEG 压缩",
        "modality": "image",
        "measured": 1.176,
        "paper": 0.9,
        "n": 50
      },
      {
        "name": "缩放 Resize",
        "modality": "image",
        "measured": 1.338,
        "paper": 1.52,
        "n": 48
      },
      {
        "name": "DiffPure",
        "modality": "image",
        "measured": 1.477,
        "paper": 1.92,
        "n": 50
      },
      {
        "name": "DiffShortcut",
        "modality": "image",
        "measured": 1.477,
        "paper": 1.6,
        "n": 50
      },
      {
        "name": "谱门限",
        "modality": "audio",
        "measured": 2.571,
        "paper": 2.37,
        "n": 45
      },
      {
        "name": "谱减法",
        "modality": "audio",
        "measured": 0.995,
        "paper": 2.56,
        "n": 46
      },
      {
        "name": "DiffWave",
        "modality": "audio",
        "measured": 2.643,
        "paper": 2.13,
        "n": 45
      },
      {
        "name": "WavePurifier",
        "modality": "audio",
        "measured": 2.426,
        "paper": 2.4,
        "n": 45
      }
    ],
    "cleanSync": 6.175,
    "total": 50
  },
  "jointAblation": [
    {
      "label": "论文基线 (MIS+CAF)",
      "portrait": "原声引导",
      "audio": "CAF",
      "celebSync": 0.85,
      "hdtfSync": 1.07,
      "wins": "基准",
      "cls": "is-ref"
    },
    {
      "label": "第四轮 (保真投影+CAF)",
      "portrait": "CAF声引导",
      "audio": "CAF",
      "celebSync": 1.005,
      "hdtfSync": 0.926,
      "wins": "15/16",
      "cls": ""
    },
    {
      "label": "仅改人像引导",
      "portrait": "原声引导",
      "audio": "CAF",
      "celebSync": 0.955,
      "hdtfSync": 1.038,
      "wins": "15/16",
      "cls": ""
    },
    {
      "label": "仅改语音算法",
      "portrait": "CAF声引导",
      "audio": "时序+分离",
      "celebSync": 0.853,
      "hdtfSync": 0.836,
      "wins": "15/16",
      "cls": ""
    },
    {
      "label": "最终联合方案",
      "portrait": "原声引导",
      "audio": "时序+分离",
      "celebSync": 0.827,
      "hdtfSync": 0.896,
      "wins": "16/16",
      "cls": "is-main"
    }
  ]
};

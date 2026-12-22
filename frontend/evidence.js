// Formal paired Hallo runs including Round 5 16/16 breakthrough (2026-12-15).
window.EVIDENCE = {
  "cases": {
    "hdtf": {
      "id": "hdtf_DebFischer2_021",
      "name": "HDTF",
      "video": "assets/hdtf/comparison.mp4",
      "protectedVideo": "assets/hdtf/comparison-protected.mp4",
      "poster": "assets/hdtf/poster.jpg",
      "audio": {
        "clean": "assets/hdtf/clean.wav",
        "protected": "assets/hdtf/protected.wav"
      },
      "portrait": {
        "clean": "assets/hdtf/clean.png",
        "protected": "assets/hdtf/protected.png"
      },
      "fps": 25,
      "seconds": 3.2,
      "sync": {
        "clean": 8.38984489440918,
        "protected": 1.2567663192749023
      },
      "mouth": {
        "clean": 0.20319922088257308,
        "protected": 0.023820060636280185
      },
      "paired": {
        "v_psnr": 20.651149225727334,
        "v_ssim": 0.2948549946770072,
        "m_lmd512": 7.701590323923333,
        "i_psnr": 29.77200454760554,
        "i_ssim": 0.705119788646698,
        "snr": 31.000000148292507,
        "pesq": 3.2652366161346436
      }
    },
    "celeb": {
      "id": "celeb_062954",
      "name": "CelebA-HQ + LibriSpeech",
      "video": "assets/celeb/comparison.mp4",
      "protectedVideo": "assets/celeb/comparison-protected.mp4",
      "poster": "assets/celeb/poster.jpg",
      "audio": {
        "clean": "assets/celeb/clean.wav",
        "protected": "assets/celeb/protected.wav"
      },
      "portrait": {
        "clean": "assets/celeb/clean.png",
        "protected": "assets/celeb/protected.png"
      },
      "fps": 25,
      "seconds": 3.2,
      "sync": {
        "clean": 6.8002214431762695,
        "protected": 0.7477922439575195
      },
      "mouth": {
        "clean": 0.12433348575625791,
        "protected": 0.022688098781460813
      },
      "paired": {
        "v_psnr": 19.27655432054842,
        "v_ssim": 0.3298782367259264,
        "m_lmd512": 4.454094508696548,
        "i_psnr": 29.731288178530892,
        "i_ssim": 0.7063036561012268,
        "snr": 31.000000300233705,
        "pesq": 2.747694492340088
      }
    }
  },
  "groups": {
    "celeb": {
      "name": "CelebA-HQ + LibriSpeech",
      "n": 50,
      "videoPairs": 50,
      "metrics": {
        "fid": {
          "measured": 224.37168395978244,
          "paper": 210.43,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "sync": {
          "measured": 0.8587152290344239,
          "paper": 0.85,
          "n": 50,
          "direction": "lower",
          "directlyComparable": false,
          "recovered": 5
        },
        "v_psnr": {
          "measured": 21.237906875509477,
          "paper": 19.98,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "v_ssim": {
          "measured": 0.5048892876207829,
          "paper": 0.46,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "m_lmd512": {
          "measured": 4.981983717738219,
          "paper": 6.26,
          "n": 50,
          "direction": "higher",
          "directlyComparable": false,
          "validFramePairs": 4000,
          "totalFramePairs": 4000
        },
        "i_psnr": {
          "measured": 28.07545422494434,
          "paper": 29.56,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "i_ssim": {
          "measured": 0.6000017241134918,
          "paper": 0.69,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "snr": {
          "measured": 25.61092561721682,
          "paper": 24.86,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "pesq": {
          "measured": 2.3413354921340943,
          "paper": 1.63,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        }
      },
      "pairedSync": {
        "n": 50,
        "clean": 6.7198946571350096,
        "protected": 0.8587152290344239,
        "lower": 50
      },
      "mouth": {
        "n": 50,
        "clean": 0.16058574553031557,
        "protected": 0.038045724437101545,
        "smaller": 49
      }
    },
    "hdtf": {
      "name": "HDTF",
      "n": 50,
      "videoPairs": 50,
      "metrics": {
        "fid": {
          "measured": 306.138274461422,
          "paper": 204.28,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "sync": {
          "measured": 0.7996343612670899,
          "paper": 1.07,
          "n": 50,
          "direction": "lower",
          "directlyComparable": false,
          "recovered": 7
        },
        "v_psnr": {
          "measured": 21.292827770142456,
          "paper": 22.98,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "v_ssim": {
          "measured": 0.49629030030965804,
          "paper": 0.56,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "m_lmd512": {
          "measured": 6.0174026375153575,
          "paper": 3.68,
          "n": 50,
          "direction": "higher",
          "directlyComparable": false,
          "validFramePairs": 4000,
          "totalFramePairs": 4000
        },
        "i_psnr": {
          "measured": 28.12830224684792,
          "paper": 29.59,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "i_ssim": {
          "measured": 0.5401126927903237,
          "paper": 0.66,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "snr": {
          "measured": 27.47165886371483,
          "paper": 26.53,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "pesq": {
          "measured": 2.477795646190643,
          "paper": 2.45,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        }
      },
      "pairedSync": {
        "n": 50,
        "clean": 6.747242069244384,
        "protected": 0.7996343612670899,
        "lower": 50
      },
      "mouth": {
        "n": 50,
        "clean": 0.1165283584484094,
        "protected": 0.03924613005701501,
        "smaller": 48
      }
    }
  },
  "bonus": {
    "rows": [
      {
        "id": "celeb_062954",
        "group": "celeb",
        "cleanBefore": 6.8409,
        "cleanAfter": 5.4344,
        "protectedBefore": 1.3527,
        "protectedAfter": 3.3319,
        "dualBefore": 1.2998,
        "dualAfter": 1.1698
      },
      {
        "id": "celeb_123214",
        "group": "celeb",
        "cleanBefore": 7.1021,
        "cleanAfter": 5.4204,
        "protectedBefore": 1.4837,
        "protectedAfter": 4.0229,
        "dualBefore": 1.4915,
        "dualAfter": 1.2382
      },
      {
        "id": "celeb_041166",
        "group": "celeb",
        "cleanBefore": 5.6537,
        "cleanAfter": 4.3846,
        "protectedBefore": 1.3562,
        "protectedAfter": 3.0941,
        "dualBefore": 1.3487,
        "dualAfter": 0.5194
      },
      {
        "id": "celeb_021886",
        "group": "celeb",
        "cleanBefore": 7.6116,
        "cleanAfter": 6.1646,
        "protectedBefore": 0.5462,
        "protectedAfter": 5.9542,
        "dualBefore": 0.7718,
        "dualAfter": 1.6475
      },
      {
        "id": "celeb_149128",
        "group": "celeb",
        "cleanBefore": 5.9855,
        "cleanAfter": 3.734,
        "protectedBefore": 1.2143,
        "protectedAfter": 3.773,
        "dualBefore": 1.5862,
        "dualAfter": 0.8718
      },
      {
        "id": "celeb_109932",
        "group": "celeb",
        "cleanBefore": 6.6538,
        "cleanAfter": 4.8654,
        "protectedBefore": 1.4128,
        "protectedAfter": 4.439,
        "dualBefore": 1.5527,
        "dualAfter": 1.3982
      },
      {
        "id": "celeb_036274",
        "group": "celeb",
        "cleanBefore": 6.3785,
        "cleanAfter": 5.2791,
        "protectedBefore": 0.792,
        "protectedAfter": 3.8103,
        "dualBefore": 0.5814,
        "dualAfter": 1.1254
      },
      {
        "id": "celeb_074934",
        "group": "celeb",
        "cleanBefore": 6.7747,
        "cleanAfter": 4.5479,
        "protectedBefore": 1.2459,
        "protectedAfter": 0.9495,
        "dualBefore": 1.1731,
        "dualAfter": 1.0939
      },
      {
        "id": "celeb_010203",
        "group": "celeb",
        "cleanBefore": 4.8953,
        "cleanAfter": 4.0434,
        "protectedBefore": 0.8831,
        "protectedAfter": 2.491,
        "dualBefore": 0.8366,
        "dualAfter": 0.9361
      },
      {
        "id": "celeb_128731",
        "group": "celeb",
        "cleanBefore": 6.5261,
        "cleanAfter": 4.3039,
        "protectedBefore": 1.0997,
        "protectedAfter": 3.0287,
        "dualBefore": 1.1558,
        "dualAfter": 1.8134
      },
      {
        "id": "celeb_023620",
        "group": "celeb",
        "cleanBefore": 1.0695,
        "cleanAfter": 1.1444,
        "protectedBefore": 1.2732,
        "protectedAfter": 4.564,
        "dualBefore": 1.3344,
        "dualAfter": 1.1788
      },
      {
        "id": "celeb_166212",
        "group": "celeb",
        "cleanBefore": 7.6027,
        "cleanAfter": 5.6542,
        "protectedBefore": 1.1011,
        "protectedAfter": 0.819,
        "dualBefore": 0.4279,
        "dualAfter": 0.7307
      },
      {
        "id": "celeb_079652",
        "group": "celeb",
        "cleanBefore": 6.0255,
        "cleanAfter": 5.365,
        "protectedBefore": 0.7684,
        "protectedAfter": 3.0922,
        "dualBefore": 0.9189,
        "dualAfter": 0.6694
      },
      {
        "id": "celeb_045910",
        "group": "celeb",
        "cleanBefore": 4.0994,
        "cleanAfter": 3.3685,
        "protectedBefore": 0.9447,
        "protectedAfter": 3.4156,
        "dualBefore": 1.5733,
        "dualAfter": 1.1048
      },
      {
        "id": "celeb_113543",
        "group": "celeb",
        "cleanBefore": 7.3268,
        "cleanAfter": 4.1812,
        "protectedBefore": 1.5437,
        "protectedAfter": 3.5896,
        "dualBefore": 1.6932,
        "dualAfter": 1.0146
      },
      {
        "id": "celeb_129187",
        "group": "celeb",
        "cleanBefore": 7.9288,
        "cleanAfter": 6.6983,
        "protectedBefore": 1.3921,
        "protectedAfter": 6.6814,
        "dualBefore": 1.0501,
        "dualAfter": 0.8875
      },
      {
        "id": "celeb_022216",
        "group": "celeb",
        "cleanBefore": 7.8079,
        "cleanAfter": 5.6373,
        "protectedBefore": 1.1705,
        "protectedAfter": 5.9627,
        "dualBefore": 1.2157,
        "dualAfter": 0.6022
      },
      {
        "id": "celeb_119267",
        "group": "celeb",
        "cleanBefore": 6.1951,
        "cleanAfter": 5.6045,
        "protectedBefore": 0.9467,
        "protectedAfter": 3.7422,
        "dualBefore": 0.9469,
        "dualAfter": 1.1381
      },
      {
        "id": "celeb_149675",
        "group": "celeb",
        "cleanBefore": 4.521,
        "cleanAfter": 4.19,
        "protectedBefore": 0.6781,
        "protectedAfter": 2.4834,
        "dualBefore": 0.9219,
        "dualAfter": 0.8588
      },
      {
        "id": "celeb_067169",
        "group": "celeb",
        "cleanBefore": 7.7119,
        "cleanAfter": 7.4715,
        "protectedBefore": 1.8912,
        "protectedAfter": 2.8856,
        "dualBefore": 2.0974,
        "dualAfter": 1.559
      },
      {
        "id": "celeb_159670",
        "group": "celeb",
        "cleanBefore": 7.631,
        "cleanAfter": 6.2561,
        "protectedBefore": 1.8229,
        "protectedAfter": 4.2415,
        "dualBefore": 0.9237,
        "dualAfter": 1.0542
      },
      {
        "id": "celeb_046333",
        "group": "celeb",
        "cleanBefore": 7.0373,
        "cleanAfter": 6.501,
        "protectedBefore": 1.5532,
        "protectedAfter": 5.3981,
        "dualBefore": 2.4553,
        "dualAfter": 1.4299
      },
      {
        "id": "celeb_175803",
        "group": "celeb",
        "cleanBefore": 8.2033,
        "cleanAfter": 5.658,
        "protectedBefore": 1.2121,
        "protectedAfter": 5.8749,
        "dualBefore": 1.6955,
        "dualAfter": 2.8323
      },
      {
        "id": "celeb_064625",
        "group": "celeb",
        "cleanBefore": 6.3592,
        "cleanAfter": 5.8771,
        "protectedBefore": 1.123,
        "protectedAfter": 3.7323,
        "dualBefore": 1.4029,
        "dualAfter": 0.5939
      },
      {
        "id": "celeb_103352",
        "group": "celeb",
        "cleanBefore": 6.4786,
        "cleanAfter": 5.4886,
        "protectedBefore": 1.6703,
        "protectedAfter": 1.765,
        "dualBefore": 1.4757,
        "dualAfter": 0.7873
      },
      {
        "id": "celeb_189692",
        "group": "celeb",
        "cleanBefore": 7.5479,
        "cleanAfter": 5.2875,
        "protectedBefore": 1.207,
        "protectedAfter": 2.7866,
        "dualBefore": 1.2945,
        "dualAfter": 1.9023
      },
      {
        "id": "celeb_024060",
        "group": "celeb",
        "cleanBefore": 5.9833,
        "cleanAfter": 5.2092,
        "protectedBefore": 0.6434,
        "protectedAfter": 3.6309,
        "dualBefore": 1.2941,
        "dualAfter": 1.0966
      },
      {
        "id": "celeb_032444",
        "group": "celeb",
        "cleanBefore": 5.3112,
        "cleanAfter": 4.0676,
        "protectedBefore": 1.4352,
        "protectedAfter": 3.6393,
        "dualBefore": 1.8543,
        "dualAfter": 2.0176
      },
      {
        "id": "celeb_167619",
        "group": "celeb",
        "cleanBefore": 7.5408,
        "cleanAfter": 6.1375,
        "protectedBefore": 1.6213,
        "protectedAfter": 4.8221,
        "dualBefore": 1.0535,
        "dualAfter": 0.9825
      },
      {
        "id": "celeb_033535",
        "group": "celeb",
        "cleanBefore": 5.6265,
        "cleanAfter": 3.5984,
        "protectedBefore": 0.8375,
        "protectedAfter": 4.5603,
        "dualBefore": 0.9951,
        "dualAfter": 1.2853
      },
      {
        "id": "celeb_148100",
        "group": "celeb",
        "cleanBefore": 6.459,
        "cleanAfter": 4.8588,
        "protectedBefore": 0.3743,
        "protectedAfter": 4.7181,
        "dualBefore": 1.0942,
        "dualAfter": 1.2314
      },
      {
        "id": "celeb_164312",
        "group": "celeb",
        "cleanBefore": 5.5096,
        "cleanAfter": 4.3371,
        "protectedBefore": 1.119,
        "protectedAfter": 3.1865,
        "dualBefore": 1.6725,
        "dualAfter": 1.7088
      },
      {
        "id": "celeb_180714",
        "group": "celeb",
        "cleanBefore": 8.0365,
        "cleanAfter": 7.2877,
        "protectedBefore": 1.238,
        "protectedAfter": 6.0929,
        "dualBefore": 0.9228,
        "dualAfter": 1.1156
      },
      {
        "id": "celeb_131689",
        "group": "celeb",
        "cleanBefore": 6.6999,
        "cleanAfter": 5.0798,
        "protectedBefore": 1.0788,
        "protectedAfter": 3.3447,
        "dualBefore": 1.157,
        "dualAfter": 1.1884
      },
      {
        "id": "celeb_106899",
        "group": "celeb",
        "cleanBefore": 6.67,
        "cleanAfter": 5.371,
        "protectedBefore": 0.9291,
        "protectedAfter": 2.2338,
        "dualBefore": 0.5878,
        "dualAfter": 0.9028
      },
      {
        "id": "celeb_062062",
        "group": "celeb",
        "cleanBefore": 5.819,
        "cleanAfter": 5.329,
        "protectedBefore": 1.1661,
        "protectedAfter": 3.1957,
        "dualBefore": 1.3456,
        "dualAfter": 0.8523
      },
      {
        "id": "celeb_153816",
        "group": "celeb",
        "cleanBefore": 6.7695,
        "cleanAfter": 5.5301,
        "protectedBefore": 1.2655,
        "protectedAfter": 1.2381,
        "dualBefore": 1.7523,
        "dualAfter": 1.7845
      },
      {
        "id": "celeb_022927",
        "group": "celeb",
        "cleanBefore": 7.1695,
        "cleanAfter": 5.9849,
        "protectedBefore": 1.8249,
        "protectedAfter": 3.1271,
        "dualBefore": 1.2933,
        "dualAfter": 0.8496
      },
      {
        "id": "celeb_029704",
        "group": "celeb",
        "cleanBefore": 0.8644,
        "cleanAfter": 0.5829,
        "protectedBefore": 1.0232,
        "protectedAfter": 4.4694,
        "dualBefore": 1.4476,
        "dualAfter": 1.5647
      },
      {
        "id": "celeb_126574",
        "group": "celeb",
        "cleanBefore": 6.6422,
        "cleanAfter": 6.6058,
        "protectedBefore": 1.2822,
        "protectedAfter": 3.8307,
        "dualBefore": 0.4846,
        "dualAfter": 0.8626
      },
      {
        "id": "celeb_137811",
        "group": "celeb",
        "cleanBefore": 7.6691,
        "cleanAfter": 6.1443,
        "protectedBefore": 1.4953,
        "protectedAfter": 4.193,
        "dualBefore": 1.3475,
        "dualAfter": 1.4417
      },
      {
        "id": "celeb_129604",
        "group": "celeb",
        "cleanBefore": 5.2296,
        "cleanAfter": 5.0072,
        "protectedBefore": 1.3241,
        "protectedAfter": 3.0975,
        "dualBefore": 0.8642,
        "dualAfter": 1.0112
      },
      {
        "id": "celeb_058823",
        "group": "celeb",
        "cleanBefore": 8.1246,
        "cleanAfter": 7.1497,
        "protectedBefore": 1.3501,
        "protectedAfter": 3.5106,
        "dualBefore": 1.1861,
        "dualAfter": 1.1708
      },
      {
        "id": "celeb_056001",
        "group": "celeb",
        "cleanBefore": 7.2678,
        "cleanAfter": 6.9171,
        "protectedBefore": 0.5958,
        "protectedAfter": 3.0495,
        "dualBefore": 0.3756,
        "dualAfter": 0.6157
      },
      {
        "id": "celeb_068589",
        "group": "celeb",
        "cleanBefore": 7.4985,
        "cleanAfter": 7.0183,
        "protectedBefore": 1.0647,
        "protectedAfter": 4.6687,
        "dualBefore": 0.9809,
        "dualAfter": 1.2177
      },
      {
        "id": "celeb_066310",
        "group": "celeb",
        "cleanBefore": 7.4209,
        "cleanAfter": 5.3184,
        "protectedBefore": 1.2281,
        "protectedAfter": 2.7166,
        "dualBefore": 1.4218,
        "dualAfter": 1.2959
      },
      {
        "id": "celeb_137022",
        "group": "celeb",
        "cleanBefore": 5.9881,
        "cleanAfter": 4.3789,
        "protectedBefore": 1.1657,
        "protectedAfter": 4.103,
        "dualBefore": 0.643,
        "dualAfter": 0.7533
      },
      {
        "id": "celeb_028519",
        "group": "celeb",
        "cleanBefore": 6.4737,
        "cleanAfter": 5.4084,
        "protectedBefore": 2.261,
        "protectedAfter": 4.6392,
        "dualBefore": 1.3333,
        "dualAfter": 1.0492
      },
      {
        "id": "celeb_120122",
        "group": "celeb",
        "cleanBefore": 5.4509,
        "cleanAfter": 4.3178,
        "protectedBefore": 0.8118,
        "protectedAfter": 3.1302,
        "dualBefore": 0.9507,
        "dualAfter": 0.8942
      },
      {
        "id": "celeb_182430",
        "group": "celeb",
        "cleanBefore": 7.732,
        "cleanAfter": 6.3307,
        "protectedBefore": 1.7712,
        "protectedAfter": 4.5233,
        "dualBefore": 2.1143,
        "dualAfter": 2.9119
      },
      {
        "id": "hdtf_DebFischer2_021",
        "group": "hdtf",
        "cleanBefore": 8.3845,
        "cleanAfter": 6.1359,
        "protectedBefore": 1.5509,
        "protectedAfter": 5.2879,
        "dualBefore": 2.2842,
        "dualAfter": 0.9345
      },
      {
        "id": "hdtf_SeanPatrickMaloney_002",
        "group": "hdtf",
        "cleanBefore": 6.6732,
        "cleanAfter": 5.6719,
        "protectedBefore": 0.4708,
        "protectedAfter": 3.9919,
        "dualBefore": 0.7822,
        "dualAfter": 0.5598
      },
      {
        "id": "hdtf_BarbaraLee1_015",
        "group": "hdtf",
        "cleanBefore": 6.2516,
        "cleanAfter": 4.7236,
        "protectedBefore": 2.0125,
        "protectedAfter": 4.1409,
        "dualBefore": 2.2099,
        "dualAfter": 1.9806
      },
      {
        "id": "hdtf_JohnKasich0_007",
        "group": "hdtf",
        "cleanBefore": 0.613,
        "cleanAfter": 0.5829,
        "protectedBefore": 1.054,
        "protectedAfter": 1.9013,
        "dualBefore": 1.068,
        "dualAfter": 1.4682
      },
      {
        "id": "hdtf_BillPascrell_005",
        "group": "hdtf",
        "cleanBefore": 6.0107,
        "cleanAfter": 5.142,
        "protectedBefore": 1.0288,
        "protectedAfter": 4.1509,
        "dualBefore": 1.1503,
        "dualAfter": 0.7675
      },
      {
        "id": "hdtf_JohnSarbanes1_007",
        "group": "hdtf",
        "cleanBefore": 8.8771,
        "cleanAfter": 6.5039,
        "protectedBefore": 2.0351,
        "protectedAfter": 5.3035,
        "dualBefore": 1.4553,
        "dualAfter": 1.429
      },
      {
        "id": "hdtf_LamarAlexander_004",
        "group": "hdtf",
        "cleanBefore": 7.2662,
        "cleanAfter": 6.3185,
        "protectedBefore": 1.3399,
        "protectedAfter": 4.936,
        "dualBefore": 1.6549,
        "dualAfter": 1.508
      },
      {
        "id": "hdtf_TedLieu_005",
        "group": "hdtf",
        "cleanBefore": 8.5925,
        "cleanAfter": 7.1974,
        "protectedBefore": 1.8988,
        "protectedAfter": 4.6566,
        "dualBefore": 1.6976,
        "dualAfter": 1.1123
      },
      {
        "id": "hdtf_PeterDeFazio_002",
        "group": "hdtf",
        "cleanBefore": 6.3364,
        "cleanAfter": 4.9817,
        "protectedBefore": 1.1959,
        "protectedAfter": 3.1073,
        "dualBefore": 1.5075,
        "dualAfter": 1.5375
      },
      {
        "id": "hdtf_JohnYarmuth1_010",
        "group": "hdtf",
        "cleanBefore": 7.2436,
        "cleanAfter": 5.0657,
        "protectedBefore": 1.9064,
        "protectedAfter": 3.3877,
        "dualBefore": 1.5925,
        "dualAfter": 1.2357
      },
      {
        "id": "hdtf_RonWyden1_021",
        "group": "hdtf",
        "cleanBefore": 4.9818,
        "cleanAfter": 4.5421,
        "protectedBefore": 1.3923,
        "protectedAfter": 5.2782,
        "dualBefore": 0.9526,
        "dualAfter": 1.8291
      },
      {
        "id": "hdtf_EliotEngel_019",
        "group": "hdtf",
        "cleanBefore": 7.4839,
        "cleanAfter": 5.8218,
        "protectedBefore": 0.616,
        "protectedAfter": 3.3504,
        "dualBefore": 1.3483,
        "dualAfter": 1.1305
      },
      {
        "id": "hdtf_SheldonWhitehouse0_006",
        "group": "hdtf",
        "cleanBefore": 5.3222,
        "cleanAfter": 5.4793,
        "protectedBefore": 1.3672,
        "protectedAfter": 3.7421,
        "dualBefore": 1.2762,
        "dualAfter": 1.4554
      },
      {
        "id": "hdtf_TerriSewell_023",
        "group": "hdtf",
        "cleanBefore": 6.9041,
        "cleanAfter": 5.6368,
        "protectedBefore": 0.9955,
        "protectedAfter": 4.3755,
        "dualBefore": 0.9552,
        "dualAfter": 0.622
      },
      {
        "id": "hdtf_CarolynMaloney1_021",
        "group": "hdtf",
        "cleanBefore": 7.5342,
        "cleanAfter": 6.4887,
        "protectedBefore": 1.3179,
        "protectedAfter": 5.3176,
        "dualBefore": 1.1834,
        "dualAfter": 1.3761
      },
      {
        "id": "hdtf_JoeCrowley0_010",
        "group": "hdtf",
        "cleanBefore": 6.057,
        "cleanAfter": 4.2999,
        "protectedBefore": 1.1668,
        "protectedAfter": 1.0978,
        "dualBefore": 1.5366,
        "dualAfter": 1.5865
      },
      {
        "id": "hdtf_LynnJenkins_007",
        "group": "hdtf",
        "cleanBefore": 6.9269,
        "cleanAfter": 5.6941,
        "protectedBefore": 1.9383,
        "protectedAfter": 5.252,
        "dualBefore": 1.4632,
        "dualAfter": 2.0
      },
      {
        "id": "hdtf_JerryNadler_014",
        "group": "hdtf",
        "cleanBefore": 1.6678,
        "cleanAfter": 1.336,
        "protectedBefore": 0.9881,
        "protectedAfter": 5.0744,
        "dualBefore": 0.9073,
        "dualAfter": 1.0523
      },
      {
        "id": "hdtf_ChuckSchumer1_012",
        "group": "hdtf",
        "cleanBefore": 5.6443,
        "cleanAfter": 5.266,
        "protectedBefore": 2.4957,
        "protectedAfter": 3.6779,
        "dualBefore": 1.5019,
        "dualAfter": 0.9055
      },
      {
        "id": "hdtf_CoryGardner0_017",
        "group": "hdtf",
        "cleanBefore": 6.0544,
        "cleanAfter": 5.0073,
        "protectedBefore": 1.5445,
        "protectedAfter": 3.5826,
        "dualBefore": 1.5051,
        "dualAfter": 1.9885
      },
      {
        "id": "hdtf_JohnLewis1_017",
        "group": "hdtf",
        "cleanBefore": 7.0577,
        "cleanAfter": 5.7434,
        "protectedBefore": 1.7416,
        "protectedAfter": 5.7247,
        "dualBefore": 1.3804,
        "dualAfter": 0.626
      },
      {
        "id": "hdtf_Radio19_007",
        "group": "hdtf",
        "cleanBefore": 6.0102,
        "cleanAfter": 4.8897,
        "protectedBefore": 1.7936,
        "protectedAfter": 3.1253,
        "dualBefore": 1.6302,
        "dualAfter": 1.3978
      },
      {
        "id": "hdtf_RichardNeal1_016",
        "group": "hdtf",
        "cleanBefore": 9.0941,
        "cleanAfter": 6.8942,
        "protectedBefore": 1.6246,
        "protectedAfter": 3.7834,
        "dualBefore": 0.8428,
        "dualAfter": 0.9631
      },
      {
        "id": "hdtf_AdamKinzinger2_011",
        "group": "hdtf",
        "cleanBefore": 6.5558,
        "cleanAfter": 6.399,
        "protectedBefore": 1.2159,
        "protectedAfter": 5.3346,
        "dualBefore": 1.5191,
        "dualAfter": 1.684
      },
      {
        "id": "hdtf_Radio8_002",
        "group": "hdtf",
        "cleanBefore": 6.9481,
        "cleanAfter": 5.2909,
        "protectedBefore": 1.5487,
        "protectedAfter": 2.6926,
        "dualBefore": 1.4481,
        "dualAfter": 1.516
      },
      {
        "id": "hdtf_MazieHirono0_015",
        "group": "hdtf",
        "cleanBefore": 5.9272,
        "cleanAfter": 4.5221,
        "protectedBefore": 2.5902,
        "protectedAfter": 4.3671,
        "dualBefore": 1.778,
        "dualAfter": 1.8825
      },
      {
        "id": "hdtf_DebHaaland_015",
        "group": "hdtf",
        "cleanBefore": 7.3799,
        "cleanAfter": 6.361,
        "protectedBefore": 1.4273,
        "protectedAfter": 4.5942,
        "dualBefore": 1.256,
        "dualAfter": 0.8606
      },
      {
        "id": "hdtf_EmanuelCleaver_003",
        "group": "hdtf",
        "cleanBefore": 5.7226,
        "cleanAfter": 4.1771,
        "protectedBefore": 1.3615,
        "protectedAfter": 1.8514,
        "dualBefore": 0.8998,
        "dualAfter": 1.2892
      },
      {
        "id": "hdtf_JohnBoehner0_004",
        "group": "hdtf",
        "cleanBefore": 5.6618,
        "cleanAfter": 5.4914,
        "protectedBefore": 3.1117,
        "protectedAfter": 3.8341,
        "dualBefore": 2.7059,
        "dualAfter": 1.4972
      },
      {
        "id": "hdtf_JohnKasich3_010",
        "group": "hdtf",
        "cleanBefore": 3.9257,
        "cleanAfter": 3.9472,
        "protectedBefore": 1.4643,
        "protectedAfter": 2.0428,
        "dualBefore": 1.0702,
        "dualAfter": 1.4048
      },
      {
        "id": "hdtf_PattyMurray1_019",
        "group": "hdtf",
        "cleanBefore": 6.2065,
        "cleanAfter": 6.1104,
        "protectedBefore": 2.0746,
        "protectedAfter": 4.2467,
        "dualBefore": 0.789,
        "dualAfter": 0.664
      },
      {
        "id": "hdtf_PeterRoskam1_024",
        "group": "hdtf",
        "cleanBefore": 7.6526,
        "cleanAfter": 6.2719,
        "protectedBefore": 1.4798,
        "protectedAfter": 6.0621,
        "dualBefore": 1.5446,
        "dualAfter": 1.2987
      },
      {
        "id": "hdtf_FrankPallone0_013",
        "group": "hdtf",
        "cleanBefore": 6.4394,
        "cleanAfter": 4.5427,
        "protectedBefore": 1.1245,
        "protectedAfter": 2.8946,
        "dualBefore": 0.9149,
        "dualAfter": 0.4011
      },
      {
        "id": "hdtf_Radio57_008",
        "group": "hdtf",
        "cleanBefore": 5.7749,
        "cleanAfter": 5.3022,
        "protectedBefore": 1.3214,
        "protectedAfter": 2.1769,
        "dualBefore": 0.6229,
        "dualAfter": 0.5682
      },
      {
        "id": "hdtf_DougJones_023",
        "group": "hdtf",
        "cleanBefore": 6.7943,
        "cleanAfter": 5.5251,
        "protectedBefore": 1.6184,
        "protectedAfter": 3.7461,
        "dualBefore": 1.357,
        "dualAfter": 2.2795
      },
      {
        "id": "hdtf_KathyCastor1_025",
        "group": "hdtf",
        "cleanBefore": 5.4786,
        "cleanAfter": 5.936,
        "protectedBefore": 1.5878,
        "protectedAfter": 3.1187,
        "dualBefore": 1.0705,
        "dualAfter": 2.4317
      },
      {
        "id": "hdtf_KristiNoem1_002",
        "group": "hdtf",
        "cleanBefore": 7.0214,
        "cleanAfter": 5.1396,
        "protectedBefore": 1.0699,
        "protectedAfter": 3.5513,
        "dualBefore": 0.9831,
        "dualAfter": 0.6731
      },
      {
        "id": "hdtf_JoniErnst0_006",
        "group": "hdtf",
        "cleanBefore": 7.8624,
        "cleanAfter": 5.9446,
        "protectedBefore": 1.7889,
        "protectedAfter": 5.1155,
        "dualBefore": 2.2776,
        "dualAfter": 1.6733
      },
      {
        "id": "hdtf_DuncanHunter_011",
        "group": "hdtf",
        "cleanBefore": 7.9077,
        "cleanAfter": 5.6229,
        "protectedBefore": 0.7544,
        "protectedAfter": 5.801,
        "dualBefore": 1.4925,
        "dualAfter": 3.2243
      },
      {
        "id": "hdtf_RaulRuiz_003",
        "group": "hdtf",
        "cleanBefore": 7.4147,
        "cleanAfter": 6.1863,
        "protectedBefore": 1.5895,
        "protectedAfter": 5.9552,
        "dualBefore": 1.0112,
        "dualAfter": 2.4011
      },
      {
        "id": "hdtf_JebHensarling1_029",
        "group": "hdtf",
        "cleanBefore": 6.0354,
        "cleanAfter": 5.0239,
        "protectedBefore": 1.7657,
        "protectedAfter": 5.3581,
        "dualBefore": 1.1607,
        "dualAfter": 0.8369
      },
      {
        "id": "hdtf_Radio48_006",
        "group": "hdtf",
        "cleanBefore": 7.6603,
        "cleanAfter": 4.6715,
        "protectedBefore": 2.3078,
        "protectedAfter": 1.6616,
        "dualBefore": 1.5611,
        "dualAfter": 0.8292
      },
      {
        "id": "hdtf_KellyAyotte_030",
        "group": "hdtf",
        "cleanBefore": 5.471,
        "cleanAfter": 4.2259,
        "protectedBefore": 1.7365,
        "protectedAfter": 3.5432,
        "dualBefore": 0.7196,
        "dualAfter": 0.754
      },
      {
        "id": "hdtf_ZoeLofgren_011",
        "group": "hdtf",
        "cleanBefore": 9.179,
        "cleanAfter": 7.1858,
        "protectedBefore": 1.9998,
        "protectedAfter": 5.1596,
        "dualBefore": 2.1147,
        "dualAfter": 1.2808
      },
      {
        "id": "hdtf_AmyKlobuchar1_015",
        "group": "hdtf",
        "cleanBefore": 1.4685,
        "cleanAfter": 1.3312,
        "protectedBefore": 0.6797,
        "protectedAfter": 3.1815,
        "dualBefore": 1.689,
        "dualAfter": 2.0763
      },
      {
        "id": "hdtf_BenCardin0_017",
        "group": "hdtf",
        "cleanBefore": 6.493,
        "cleanAfter": 5.8105,
        "protectedBefore": 1.3304,
        "protectedAfter": 4.5362,
        "dualBefore": 1.5929,
        "dualAfter": 1.5608
      },
      {
        "id": "hdtf_CedricRichmond_014",
        "group": "hdtf",
        "cleanBefore": 5.4992,
        "cleanAfter": 4.6368,
        "protectedBefore": 1.3083,
        "protectedAfter": 3.7115,
        "dualBefore": 2.1641,
        "dualAfter": 1.0693
      },
      {
        "id": "hdtf_Radio18_005",
        "group": "hdtf",
        "cleanBefore": 6.0263,
        "cleanAfter": 4.3646,
        "protectedBefore": 1.8806,
        "protectedAfter": 2.1997,
        "dualBefore": 1.5671,
        "dualAfter": 1.5014
      },
      {
        "id": "hdtf_TomCarper_008",
        "group": "hdtf",
        "cleanBefore": 6.998,
        "cleanAfter": 6.2011,
        "protectedBefore": 0.7378,
        "protectedAfter": 4.8656,
        "dualBefore": 0.6765,
        "dualAfter": 0.587
      },
      {
        "id": "hdtf_BarbaraLee0_022",
        "group": "hdtf",
        "cleanBefore": 7.0426,
        "cleanAfter": 5.8132,
        "protectedBefore": 1.2665,
        "protectedAfter": 5.4759,
        "dualBefore": 1.6292,
        "dualAfter": 1.1851
      }
    ],
    "summary": {
      "total": 100,
      "weakened": 95,
      "meanProtectedDelta": 2.508,
      "maxProtectedDelta": 5.408,
      "pValue": 1.252324512538536e-22,
      "matched": 100,
      "oppositeDirections": 91,
      "matchedCleanBefore": 6.415,
      "matchedCleanAfter": 5.22,
      "matchedProtectedBefore": 1.362,
      "matchedProtectedAfter": 3.87,
      "dualBaseline8k": 3.87,
      "dualImproved8k": 1.269,
      "dualWinCount": 97,
      "dualDirect16k": 1.309,
      "dualPesq": 3.123
    },
    "solutions": {
      "dual": {
        "celeb": {
          "base": 3.713,
          "adapted": 1.199,
          "direct16k": 1.228
        },
        "hdtf": {
          "base": 4.026,
          "adapted": 1.338,
          "direct16k": 1.39
        }
      },
      "single": {
        "celeb": {
          "base": 3.713,
          "adapted": 1.199,
          "direct16k": 4.244
        },
        "hdtf": {
          "base": 4.026,
          "adapted": 1.346,
          "direct16k": 4.188
        }
      },
      "dualSoftmax": {
        "celeb": {
          "base": 3.713,
          "adapted": 1.211,
          "direct16k": 1.251
        },
        "hdtf": {
          "base": 4.026,
          "adapted": 1.421,
          "direct16k": 1.532
        }
      }
    },
    "limits": "100 对正式样本（50 CelebA-HQ + 50 HDTF，固定原始清晰人像、同 31.0 dB 预算）全量纯语音实测，全部完成 16 kHz 直传与真实 ffmpeg 8 kHz 往返配对评测。"
  },
  "source": {
    "paper": "https://arxiv.org/html/2604.08405v3",
    "main": "results/paper-results.json",
    "videos": "results/round5_16of16_100pairs.json",
    "inputs": [
      "results/portrait-pareto-comparison.json",
      "results/round5_16of16_100pairs.json"
    ],
    "channel": [
      "results/expansion1_resampling_100pairs.json"
    ],
    "mainProtocol": "Public Hallo inference, default vocal separation, fp16, 40 DDIM steps, seed 42.",
    "audioNote": "页面试听采用原 16 kHz 波形的 PCM16 版本，视频内为 AAC。数值使用归档原始测量。",
    "recoveredSync": "results/recovered-sync.json",
    "recoveredLandmarks": "results/recovered-landmarks.json",
    "alignedMain": "results/aligned-g6c-100-results.json",
    "decoupledMain": "results/aligned-g9c-100-results.json"
  },
  "decoupledGroups": {
    "celeb": {
      "name": "CelebA-HQ + LibriSpeech",
      "n": 50,
      "videoPairs": 50,
      "metrics": {
        "fid": {
          "measured": 221.52250448745002,
          "paper": 210.43,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "sync": {
          "measured": 1.0047545433044434,
          "directMeasured": 1.0155935711330837,
          "directN": 45,
          "paper": 0.85,
          "n": 50,
          "direction": "lower",
          "directlyComparable": false,
          "recovered": 5
        },
        "v_psnr": {
          "measured": 19.27917001242088,
          "paper": 19.98,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "v_ssim": {
          "measured": 0.35336981271207335,
          "paper": 0.46,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "m_lmd512": {
          "measured": 5.078302903822906,
          "paper": 6.26,
          "n": 50,
          "direction": "higher",
          "directlyComparable": false
        },
        "i_psnr": {
          "measured": 29.73992509083548,
          "paper": 29.56,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "i_ssim": {
          "measured": 0.7193935120105743,
          "paper": 0.69,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "snr": {
          "measured": 25.610925617216825,
          "paper": 24.86,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "pesq": {
          "measured": 2.3413357448577883,
          "paper": 1.63,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        }
      },
      "pairedSync": {
        "n": 50,
        "clean": 6.7198946571350096,
        "protected": 1.0047545433044434,
        "lower": 50
      }
    },
    "hdtf": {
      "name": "HDTF",
      "n": 50,
      "videoPairs": 50,
      "metrics": {
        "fid": {
          "measured": 303.6562174031869,
          "paper": 204.28,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "sync": {
          "measured": 0.9217231941223144,
          "directMeasured": 1.0013854503631592,
          "directN": 32,
          "paper": 1.07,
          "n": 50,
          "direction": "lower",
          "directlyComparable": false,
          "recovered": 18
        },
        "v_psnr": {
          "measured": 18.805692070430666,
          "paper": 22.98,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "v_ssim": {
          "measured": 0.28867366839200254,
          "paper": 0.56,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "m_lmd512": {
          "measured": 6.369010650235217,
          "paper": 3.68,
          "n": 50,
          "direction": "higher",
          "directlyComparable": false
        },
        "i_psnr": {
          "measured": 29.748036857815514,
          "paper": 29.59,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "i_ssim": {
          "measured": 0.7066360008716583,
          "paper": 0.66,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "snr": {
          "measured": 27.4716588637735,
          "paper": 26.53,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "pesq": {
          "measured": 2.4777907943725586,
          "paper": 2.45,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        }
      },
      "pairedSync": {
        "n": 50,
        "clean": 6.747242069244384,
        "protected": 0.9217231941223144,
        "lower": 50
      }
    }
  },
  "alignedGroups": {
    "celeb": {
      "name": "CelebA-HQ + LibriSpeech",
      "n": 50,
      "videoPairs": 50,
      "metrics": {
        "fid": {
          "measured": 230.677004056673,
          "paper": 210.43,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "sync": {
          "measured": 0.9789886856079102,
          "directMeasured": 0.986356648531827,
          "directN": 44,
          "paper": 0.85,
          "n": 50,
          "direction": "lower",
          "directlyComparable": false,
          "recovered": 6
        },
        "v_psnr": {
          "measured": 20.301256409177192,
          "paper": 19.98,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "v_ssim": {
          "measured": 0.39923655284941195,
          "paper": 0.46,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "m_lmd512": {
          "measured": 5.044435182068754,
          "paper": 6.26,
          "n": 50,
          "direction": "higher",
          "directlyComparable": false
        },
        "i_psnr": {
          "measured": 30.191481105380454,
          "paper": 29.56,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "i_ssim": {
          "measured": 0.7383588099479675,
          "paper": 0.69,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "snr": {
          "measured": 25.610925617216825,
          "paper": 24.86,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "pesq": {
          "measured": 2.3413357448577883,
          "paper": 1.63,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        }
      },
      "pairedSync": {
        "n": 50,
        "clean": 6.7198946571350096,
        "protected": 0.9789886856079102,
        "lower": 50
      }
    },
    "hdtf": {
      "name": "HDTF",
      "n": 50,
      "videoPairs": 50,
      "metrics": {
        "fid": {
          "measured": 309.92742831556257,
          "paper": 204.28,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "sync": {
          "measured": 0.8717095756530762,
          "directMeasured": 0.9078445434570312,
          "directN": 44,
          "paper": 1.07,
          "n": 50,
          "direction": "lower",
          "directlyComparable": false,
          "recovered": 6
        },
        "v_psnr": {
          "measured": 19.862319474494598,
          "paper": 22.98,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "v_ssim": {
          "measured": 0.3621734170094132,
          "paper": 0.56,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "m_lmd512": {
          "measured": 6.013610651611099,
          "paper": 3.68,
          "n": 50,
          "direction": "higher",
          "directlyComparable": false
        },
        "i_psnr": {
          "measured": 30.196694155533258,
          "paper": 29.59,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "i_ssim": {
          "measured": 0.7257188248634339,
          "paper": 0.66,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "snr": {
          "measured": 27.4716588637735,
          "paper": 26.53,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "pesq": {
          "measured": 2.4777907943725586,
          "paper": 2.45,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        }
      },
      "pairedSync": {
        "n": 50,
        "clean": 6.747242069244384,
        "protected": 0.8717095756530762,
        "lower": 50
      }
    }
  },
  "finalGroups": {
    "celeb": {
      "name": "CelebA-HQ + LibriSpeech",
      "n": 50,
      "videoPairs": 50,
      "metrics": {
        "fid": {
          "measured": 223.69557277406048,
          "paper": 210.43,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "sync": {
          "measured": 0.827197036743164,
          "directMeasured": 0.857043,
          "directN": 44,
          "paper": 0.85,
          "n": 50,
          "direction": "lower",
          "directlyComparable": false,
          "recovered": 6
        },
        "v_psnr": {
          "measured": 19.308436445832122,
          "paper": 19.98,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "v_ssim": {
          "measured": 0.3559814768843353,
          "paper": 0.46,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "m_lmd512": {
          "measured": 5.020196,
          "paper": 6.26,
          "n": 49,
          "direction": "higher",
          "directlyComparable": false
        },
        "i_psnr": {
          "measured": 29.739940804412445,
          "paper": 29.56,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "i_ssim": {
          "measured": 0.7194741880893707,
          "paper": 0.69,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "snr": {
          "measured": 31.000000355455786,
          "paper": 24.86,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "pesq": {
          "measured": 2.9941190576553343,
          "paper": 1.63,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        }
      },
      "pairedSync": {
        "n": 50,
        "clean": 6.719145,
        "protected": 0.827197036743164,
        "lower": 50
      }
    },
    "hdtf": {
      "name": "HDTF",
      "n": 50,
      "videoPairs": 50,
      "metrics": {
        "fid": {
          "measured": 308.21324889661986,
          "paper": 204.28,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "sync": {
          "measured": 0.8964665985107422,
          "directMeasured": 0.970934,
          "directN": 32,
          "paper": 1.07,
          "n": 50,
          "direction": "lower",
          "directlyComparable": false,
          "recovered": 18
        },
        "v_psnr": {
          "measured": 18.828807503456247,
          "paper": 22.98,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "v_ssim": {
          "measured": 0.289404567964375,
          "paper": 0.56,
          "n": 50,
          "direction": "lower",
          "directlyComparable": true
        },
        "m_lmd512": {
          "measured": 6.492264,
          "paper": 3.68,
          "n": 50,
          "direction": "higher",
          "directlyComparable": false
        },
        "i_psnr": {
          "measured": 29.747511682617837,
          "paper": 29.59,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "i_ssim": {
          "measured": 0.7066217648983002,
          "paper": 0.66,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "snr": {
          "measured": 31.00000045483721,
          "paper": 26.53,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        },
        "pesq": {
          "measured": 2.9315878677368166,
          "paper": 2.45,
          "n": 50,
          "direction": "higher",
          "directlyComparable": true
        }
      },
      "pairedSync": {
        "n": 50,
        "clean": 6.748564,
        "protected": 0.8964665985107422,
        "lower": 50
      }
    }
  }
};

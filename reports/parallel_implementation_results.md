# Wyniki syntezy i timingu

Wszystkie warianty P=1/P=2/P=5 ponownie zsyntezowano i zaimplementowano
w Vivado 2024.1, aby otrzymac porownywalne wyniki. Cel: `xc7z020clg400-1`.
Wyniki sa zestawione ponizej.

## Porownanie P=1/P=2/P=5 w Vivado 2024.1

| Wariant | LUT synteza | FF synteza | DSP48E1 | BRAM |
|---|---:|---:|---:|---|
| [P=1](./vivado_utilization_serial_2024.1.rpt) | 1053 | 72 | 5 | 3 RAMB18E1 |
| [P=2](./vivado_utilization_parallel2_2024.1.rpt) | 2069 | 121 | 10 | 1 RAMB36E1 + 1 RAMB18E1 |
| [P=5](./vivado_utilization_parallel5_2024.1.rpt) | 4908 | 278 | 25 | 3 RAMB18E1 |

| Okres | Czestotliwosc | P=1 WNS/TNS | P=2 WNS/TNS | P=5 WNS/TNS | Zamkniecie |
|---:|---:|---:|---:|---:|---|
| 40 ns | 25 MHz | [0.194 / 0.000](./vivado_timing_serial_40ns_2024.1.rpt) ns | [-1.874 / -45.094](./vivado_timing_parallel2_40ns_2024.1.rpt) ns | [-1.740 / -98.327](./vivado_timing_parallel5_40ns_2024.1.rpt) ns | tylko P=1 |
| 45 ns | 22.222 MHz | [2.105 / 0.000](./vivado_timing_serial_45ns_2024.1.rpt) ns | [0.426 / 0.000](./vivado_timing_parallel2_45ns_2024.1.rpt) ns | [0.858 / 0.000](./vivado_timing_parallel5_45ns_2024.1.rpt) ns | wszystkie |

Zasoby po trasowaniu przy 45 ns:

| Wariant | LUT | FF | DSP48E1 | BRAM |
|---|---:|---:|---:|---|
| P=1 | 1039 | 72 | 5 | 3 RAMB18E1 |
| P=2 | 1883 | 121 | 10 | 1 RAMB36E1 + 1 RAMB18E1 |
| P=5 | 4761 | 278 | 25 | 3 RAMB18E1 |

P=5 wykorzystuje 25 DSP48E1, zgodnie z piecioma rownoleglymi MAC-ami, oraz
mapuje ROM wag i bufor wejscia do BRAM. Przy 45 ns przepustowosc teoretyczna
wynosi ok. 7 781 obrazow/s dla P=1, 14 236 dla P=2 i 28 344 dla P=5
(odpowiednio 2856, 1561 i 784 takty na obraz; bez resetu/backpressure).
Raporty dla tego porownania sa zapisane jako `*2024.1*.rpt` w `reports/`.

## Zakres

Wariant P=2 liczy dwa wyjscia warstwy jednoczesnie. Wyniki nadal sa emitowane
po jednym bajcie przez interfejs valid/ready. Pary wag sa zapisane w
16-bitowej synchronicznej pamieci ROM.

Wariant P=5 liczy piec wyjsc jednoczesnie. Jego piec wag jest pakowanych w
40-bitowe slowo synchronicznej pamieci ROM. Symulacja MyHDL i RTL potwierdza
zgodnosc bitowa; synteza i routed timing sa uwzglednione w porownaniu 2024.1.

## Zgodnosc i liczba taktow

Testy MyHDL porownuja wszystkie 10 bajtow wyjscia z referencja Python dla
wejsc zerowych, maksymalnych i losowych. Sprawdzaja tez backpressure.

| Wariant | Taktow obliczen i emisji | Taktow ladowania | Razem |
|---|---:|---:|---:|
| P=1 | 2600 | 256 | 2856 |
| P=2 | 1305 | 256 | 1561 |
| P=5 | 528 | 256 | 784 |

Pomiar nie obejmuje resetu ani dodatkowych taktow wynikajacych z backpressure.
P=5: testy MyHDL przechodza dla wektorow zerowych, maksymalnych i losowych,
takze przy backpressure. RTL co-simulation i synteza/routed timing P=5
przechodza.

## Aktualna walidacja RTL

- `python -m unittest -v tests.test_fc_rtl`: testy ko-symulacji RTL dla P=1,
  P=2 i P=5 przechodza.
- Wspolsymulacje aktualnego RTL wykonano na Icarus Verilog 12.0 z MyHDL
  0.11.52. Kazdy wariant sprawdzono dla wejscia zerowego, maksymalnego i
  deterministycznego losowego; wszystkie bajty wyjscia zgadzaja sie bit w bit
  z referencja Python. Testy obejmuja tez backpressure na wyjsciu.
- Wspolne porownanie P=1/P=2/P=5 wykonano w Vivado 2024.1. Wszystkie warianty
  zamykaja timing przy 45 ns; przy 40 ns zamyka go tylko P=1. Szczegoly i
  raporty `*2024.1*.rpt` znajduja sie w sekcji porownawczej powyzej.

## Test na zbiorze MNIST

Ewaluator:

```bash
python scripts/evaluate_mnist.py --myhdl-samples 10 \
  --json-out reports/mnist_test_set_results.json
```

Wykorzystano oficjalny podzial testowy MNIST `t10k`: 10 000 obrazow 28x28.
Skrypt pobiera dane w razie potrzeby i sprawdza MD5 plikow. Model float
otrzymuje piksele podzielone przez 255, a model int8 piksele 0-255 (skala 1,
zero point 0).

| Ewaluowany model | Dokladnosc top-1 |
|---|---:|
| Pelny model float ONNX | 98.90% |
| Pelny model int8 ONNX | 98.92% |
| Referencja Python warstwy 256->10 na cechach int8 | 98.92% |

Predykcje referencji Python i pelnego modelu int8 sa zgodne dla wszystkich
10 000 obrazow, a wyjscia bajtowe sa zgodne dla 10 000/10 000 wektorow
(100 000/100 000 bajtow). Wczesniejsza rozbieznosc dotyczyla obrazu o indeksie
4951, kanalu 6: iloczyn w `QLinearMatMul` jest blisko polowy miedzy liczbami.
Requantyzacja sprzetowa wykonywala zaokraglenie fixed-point bez posredniego
zaokraglenia iloczynu do float32, przez co wynik wynosil 77 zamiast 76. Obecna
wersja odtwarza zaokraglenie iloczynu float32 za pomoca arytmetyki calkowitej.

Symulacje cyklowe MyHDL dla P=1, P=2 i P=5 wykonano na 11 rzeczywistych
wektorach: dziesieciu rownomiernie rozmieszczonych probkach oraz probce 4951,
wykrytej jako przypadek graniczny float32. Wszystkie trzy warianty zgadzaja
sie bajt w bajt z referencja Python i ONNX Runtime na 11/11 wektorach;
poprawnie klasyfikuja 11/11 probek. Nie jest to pomiar dokladnosci sprzetowej
na calym zbiorze ani pelny test RTL na 10 000 obrazach. Szczegolowe wyniki,
sumy kontrolne i hash'e modeli sa w
[mnist_test_set_results.json](./mnist_test_set_results.json).

## Pozostale walidacje

- Raporty nie zawieraja opoznien wejscia/wyjscia, wiec nie potwierdzaja
  zamkniecia timingowego na poziomie calej plytki lub systemu.

# Plan projektu ESL 2

## Cel

Zaprojektować i przeanalizować ostatnią warstwę klasyfikatora MNIST o wymiarze
256 -> 10. Warstwa przyjmuje 256 aktywacji uint8 z poprzednich operacji modelu,
współczynnikami wag są liczby int8, a wynikowa część jest int8/uint8 po
kwantyzacji.

W pierwszej wersji używamy:

- jednej jednostki MAC,
- 32-bitowego akumulatora,
- potoku po wejściach z II = 1,
- 2560 operacji MAC na obraz,
- wag zapisywanych w pamięci BRAM po syntezie.

## Etap 1: Pobranie i analiza modelu

- Pobrać model `mnist-12-int8.onnx`.
- Sprawdzić graf ONNX i znaleźć warstwę `256 -> 10`.
- Odczytać:
  - wagi i bias,
  - zero pointy wejścia i wag,
  - skale wejścia i wag,
  - parametr requantisation,
  - zero point i skalę wyniku.
- Potwierdzić prowadzącemu, że dokładnie ten model jest dozwolony.

## Etap 2: Wzorzec programowy

- Zaimplementować liczenie warstwy w Pythonie.
- Odwzorować kolejność operacji ONNX:
  - QLinearMatMul,
  - akumulacja int32,
  - requantisation,
  - bias przez QLinearAdd,
  - końcowa requantisation uint8.
- Porównać wynik z ONNX Runtime.
- Zapisać testy dla:
  - wejścia zerowego,
  - wejścia pełnego,
  - wejść losowych,
  - błędnego kształtu wejścia.
- Wymagany wynik: zgodność bit w bit.

## Etap 3: Implementacja MyHDL - wersja podstawowa

- Przyjąć 256 wejść uint8.
- Przygotować:
  - FSM `LOAD`,
  - FSM `MAC`,
  - fazę requantisation,
  - fazę dodania biasu,
  - stan przekazywania wyniku.
- Ładować wejścia do pamięci wejściowej.
- Przechowywać wagi w pamięci 2560 elementów.
- Wykonywać jedna operację MAC na takt po rozgrzaniu potoku.
- Użyć akumulatora 32-bitowego.
- Zaimplementować stałoprzecinkowe mnożniki requantisation.
- Zadbać o zgodne zaokrąglanie i saturację do zakresu uint8.

## Etap 4: Testy MyHDL i generowanie RTL

- Symulować implementację MyHDL.
- Porównać 10 wyników z wzorcem Pythonowym.
- Przeprowadzić testy dla wejść losowych i wartości skrajnych.
- Testowo sprawdzić requantisation w całym możliwym zakresie akumulatora.
- Wygenerować Verilog przez:

  ```bash
  source .venv/bin/activate
  python -m mnist_fc.convert_fc
  ```

- Wygenerowany RTL zapisuje się w `build/mnist_fc_serial.v`.

## Etap 5: Test RTL

- Zainstalować dostępny symulator RTL albo skorzystać z narzędzia uczelnianego.
- Napisać testbench podający reset i 256 wejść.
- Wykonywać wynik dla obrazów testowych.
- Porównać każdy z 10 wyników z wzorcem ONNX.
- Nie wystarcza porównanie tylko rozpoznanej cyfry; porównujemy bajty wyjść.

## Etap 6: Synteza w Vivado

- Wybierać dokładny układ Zynq-7000 wymagany na zajęciach.
- Dodać projekt Vivado z wygenerowanym Verilogiem.
- Uruchomić syntezę wersji podstawowej.
- Zapisać:
  - liczbę LUT,
  - liczbę FF,
  - liczbę DSP,
  - liczbę BRAM,
  - częstotliwość zegara,
  - liczba taktów na obraz.
- Potwierdzić, że tablica wag została zmapowana do BRAM.
- Sprawdzić, czy układ pomieści się w docelowym Zynq-7000.

## Etap 7: Wersja równoległa

Zaimplementowano warianty rozwijane po wyjściach:

- P=2 MAC, liczące dwa wyjścia równolegle.
- P=5 MAC, liczące pięć wyjść równolegle.

Wariant P=5 został zsyntetyzowany i zaimplementowany; porownywalne wyniki
P=1/P=2/P=5 sa w raporcie implementacji.

Dla każdej liczby MAC-ów zmierzyć:

- liczbę taktów na obraz,
- throughput,
- LUT,
- DSP,
- BRAM,
- zużycie rejestrów.

## Etap 8: Porównanie

Przygotować tabelę:

| Wersja | MAC | II | Taktów/obraz | LUT | DSP | BRAM | Zgodność |
|---|---:|---:|---:|---:|---:|---:|---|
| Pojedynczy MAC | 1 | 1 | 2600 + 256 | 1053 | 5 | 3 RAMB18E1 | PASS |
| P=2 | 2 | 1 | 1305 + 256 | 2069 | 10 | 1 RAMB36E1 + 1 RAMB18E1 | PASS |
| P=5 | 5 | 1 | 528 + 256 | 4908 | 25 | 3 RAMB18E1 | PASS |

Wyniki syntezy i timingu porownano w tej samej wersji Vivado 2024.1. Przy
45 ns timing zamyka sie dla wszystkich wariantow; przy 40 ns tylko P=1 zamyka
timing. WNS przy 45 ns wynosi 2.105 ns (P=1), 0.426 ns (P=2) i 0.858 ns
(P=5).

Dodać wykresy lub krótki rozdział opisujący:

- czasowościową zajętość,
- koszt sprzętowy,
- wpływ równoległości,
- kompromis szybkość - zasoby,
- dokładność bitową.

## Etap 9: Dokumentacja i prezentacja

- Opisać cel i architekturę.
- Włożyć schemat blokowy.
- Dodać schemat FSM.
- Włożyć fragmenty generowanego Veriloga.
- Pokazać wyniki symulacji.
- Pokazać raporty syntezy Vivado.
- Dodać tabelę porównawczą.
- Opisać problemy i sposób ich rozwiązania.
- Przygotować krótką prezentację wyników.

## Aktualny stan

- Model ONNX pobrany i przeanalizowany.
- Zidentyfikowano warstwę 256 -> 10.
- Przygotowano wzorzec Pythonowy.
- Przygotowano implementację MyHDL z jednym MAC-em.
- Przygotowano testy ONNX i MyHDL.
- Wygenerowano Verilog.
- Wszystkie obecne testy Python/MyHDL przechodzą.
- Testy ko-symulacji aktualnego RTL dla P=1, P=2 i P=5 przechodzą w Icarus Verilog
  12.0 z MyHDL 0.11.52. Dla wejścia zerowego, maksymalnego i losowego wszystkie
  bajty wyjścia zgadzają się bit w bit z wzorcem Pythonowym; sprawdzono też
  zatrzymanie odbioru wyników.
- Wariant P=5 został dodany w MyHDL. Testy obejmują wejścia zerowe,
  maksymalne i losowe, backpressure oraz konwersję do RTL z 40-bitowym ROM-em
  wag. Symulacja MyHDL i RTL co-simulation w Icarus potwierdzają zgodność
  bitową; synteza i timing Vivado są wykonane i zestawione z P=1/P=2.
- Oficjalny zbiór testowy MNIST `t10k` (10 000 obrazów) pobrano i
  zweryfikowano sumami MD5. Referencja warstwy zgadza się bit w bit z modelem
  int8 na wszystkich obrazach. Symulacje cyklowe MyHDL P=1, P=2 i P=5
  zgadzają się z ONNX Runtime na 11 wybranych obrazach, w tym przypadku
  granicznym zaokrąglenia float32.
- Rejestr po requantyzacji wykorzystuje istniejący stan `REQUANTIZE`, więc
  liczba cykli na obraz się nie zmieniła.
- Pierwszy raport Vivado pokazał, że pierwotny ROM wag był realizowany w LUT;
  sama wskazówka `rom_style` nie zmieniła mapowania.
- ROM wag rozdzielono na dwa banki i zmieniono ich inicjalizację na pliki
  `$readmemh`. Ponowna synteza Vivado potwierdziła dwa banki wag w BRAM oraz
  osobną BRAM dla bufora wejściowego: 3 x RAMB18E1 łącznie.
- Wspólną syntezę oraz routed timing P=1/P=2/P=5 wykonano w Vivado 2024.1
  dla `xc7z020clg400-1`. Przy 45 ns wszystkie trzy warianty zamykają timing;
  przy 40 ns tylko P=1.
- Rejestr po requantyzacji poprawił WNS przy 40 ns o około 13 ns względem
  poprzedniej wersji, bez zmiany liczby cykli.

Następny krok:

1. Sprawdzić z prowadzącym wymagany zegar, zapas timingowy, testbench RTL i
   zakres wariantów do prezentacji.
2. Przygotować diagram blokowy/FSM, raport końcowy i prezentację.

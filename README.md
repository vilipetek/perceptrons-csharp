# perceptrons-csharp

Three small neural networks in C#, written from scratch without any libraries.
They are meant for reading: each one adds a single idea to the one before.

| Class | What it does | Trained with |
|---|---|---|
| `BinaryPerceptron` | One neuron that answers yes or no | Perceptron rule |
| `MulticlassPerceptron<T>` | One neuron per class, and the highest score wins | Perceptron rule |
| `Network` | Layers of neurons, where each layer works with the results of the one before | Backpropagation with momentum |

## How it works

### One neuron

One neuron multiplies every input by a weight, adds everything up together
with a bias, and says yes if the result is above zero. When it is wrong, its
weights move a little towards the right answer.

![One neuron](docs/perceptron.svg)

### One neuron per class: side by side

To choose between several answers, take one neuron for each. They all look at
the same inputs, and each gives a score for its own class. The highest score
wins. The neurons do not work together: each one is still a single neuron like
the one above.

![Ten neurons score the same picture of a 3, and the neuron for 3 wins](docs/multiclass.svg)

The scores are real. They come from the ten neurons that the demo calls
"beginner". After a wrong answer, the right class moves towards the inputs and
the wrongly chosen one away from them.

### A hidden layer: one after the other

Here the neurons do work together. The orange ones in the middle do not give an
answer. They pass their results on, and the output neurons work only with those
results and never see the inputs. This step in between is what is new, and it
makes it possible to separate groups that no straight line can.

![Two inputs, a hidden layer of three neurons and two output neurons, with all numbers](docs/network.svg)

After every example, the error at the output is passed back through the weights,
so that every neuron gets its share of the blame. The numbers in the picture are
a complete example that you can follow by hand. The tests check the code against
it.

So the neurons in both pictures are the same kind of building block. The
difference is how they are connected:

| | Side by side | One after the other |
|---|---|---|
| Steps from input to answer | One | Two or more |
| What a neuron does | Scores its own class | Passes its result to the next layer |
| Can learn XOR | No | Yes |
| Class in this project | `MulticlassPerceptron<T>` | `Network` |

You will also find the second kind under the name multilayer perceptron.

## Build and run

You need the .NET 10 SDK. The networks and the demo use no packages. Only the
tests do: they are written with [xUnit](https://xunit.net), which is downloaded
the first time you build them.

### In VS Code

1. Choose **File > Open Folder** and open the `perceptrons-csharp` folder.
2. Install the recommended C# extension when VS Code offers it. You can also
   find it by typing `@recommended` in the Extensions view.
3. Open **Run and Debug** with **Ctrl+Shift+D**.
4. Choose what to run in the list at the top:

   | Name | What it does |
   |---|---|
   | Demo | Shows what each of the three networks can do |
   | Tests | Runs the 25 tests and lists them |

5. Press **F5**. VS Code builds the program and starts it in the debugger. The
   output appears in the **Terminal** panel.

To watch a network learn, click to the left of a line number in one of the
`Learn` methods before you start. The program stops there, and you can look at
the weights and go on step by step with **F10**.

To run something without the debugger, choose **Terminal > Run Task** and then
"run demo" or "run tests".

### In the terminal

```bash
dotnet run --project Demo
dotnet test
```

## What you should see

The demo has four parts. They show what each network can do, and where a single
neuron fails. The random numbers are the same in every run, so you should get
the same results.

### One neuron learns NAND

```
1. One neuron learns NAND
-------------------------
Round 1: 2 of 4 right, now weights -1 and -1, bias 0
Round 2: 1 of 4 right, now weights -2 and -1, bias 1
Round 3: 1 of 4 right, now weights -2 and -1, bias 2
Round 4: 2 of 4 right, now weights -2 and -2, bias 2
Round 5: 3 of 4 right, now weights -2 and -1, bias 3
Round 6: 4 of 4 right, now weights -2 and -1, bias 3

  0 NAND 0 = 1
  0 NAND 1 = 1
  1 NAND 0 = 1
  1 NAND 1 = 0
```

NAND is always 1, except when both inputs are 1. In every round the neuron sees
all four examples and corrects its weights after each wrong answer. After six
rounds it gets all four right. You can check the last line by hand: with both
inputs at 1 the total is 3 - 2 - 1 = 0. That is not above zero, so the answer
is 0.

### The same neuron cannot learn XOR

```
2. The same neuron cannot learn XOR
-----------------------------------
Still wrong after 1000 rounds: no straight line separates the two answers.
```

XOR is 1 if exactly one of the inputs is 1. This failure is expected, and it is
the reason why part 4 needs more than one neuron.

### Ten neurons read digits

Two groups of ten neurons learn to read, with one neuron per digit. The beginner
sees only ten clean digits. The practised one sees 20,000 pictures, most of them
with a few wrong pixels.

**The digits you see here look damaged on purpose.** They are the test: in every
picture, 4 of the 35 pixels are flipped at random, so that ink becomes paper or
paper becomes ink. Can the neurons still read a digit that is not perfect? Here
is the 1 before and after:

```
clean   damaged

..#..    ..#..
.##..    .##..
..#..    ..#..
..#..    .##.#
..#..    ..#.#
..#..    ..#..
.###.    ..##.
```

The demo prints all ten damaged digits, from 0 to 9, and below them the answers
of both groups. `(!)` marks a mistake:

```
3. Ten neurons read digits
--------------------------
The beginner learned ten clean 5x7 digits in 5 rounds.
The practised one learned from 20,000 pictures with up to 6 flipped pixels.
Now both get new pictures with 4 of the 35 pixels flipped:

  .###.   ..#..   .###.   #.##.   ...#.   #####   ..##.   #####   .###.   .###.
  #....   .##..   #.#.#   #..##   ..##.   #....   .#...   ...##   #...#   #...#
  ...##   ..#..   .#...   ..#..   .#.#.   #.##.   #....   #..#.   ....#   #...#
  #.#.#   .##.#   ...#.   ...#.   #..##   .#..#   #.#..   .....   .##..   .##.#
  ##...   ..#.#   ..#..   ....#   ####.   ....#   #...#   .#.#.   ....#   .....
  #...#   ..#..   ##...   #...#   ...##   ##.##   #.#.#   .#...   #...#   #.##.
  ####.   ..##.   #####   .###.   #..#.   .###.   ####.   .#...   ####.   .##..

    0     6 (!)     2       3       4       5       6     4 (!)     8       9     beginner
    0       1       2       3       4       5       6       7       8       9     practised

Right answers in 1000 tries per digit:

Pixels flipped   Beginner   Practised
             0       100%        100%
             2        93%        100%
             4        80%         99%
             6        66%         97%
             8        52%         89%
```

The beginner takes the 1 for a 6 and the 7 for a 4. The practised one gets all
ten right.

Both groups learn with the same rule, so the difference comes only from the
pictures they learned from. The table at the end shows how much that helps when
more pixels are wrong. Guessing would be right in 10% of the cases.

### A hidden layer solves XOR

```
4. A hidden layer solves XOR
----------------------------
Output for each input while learning:

 Round   0^0   0^1   1^0   1^1   worst error
     0  0.52  0.53  0.53  0.54   0.54
   200  0.49  0.50  0.51  0.51   0.51
   400  0.34  0.56  0.57  0.57   0.57
   600  0.10  0.84  0.84  0.23   0.23
   800  0.05  0.92  0.92  0.12   0.12
  1000  0.03  0.94  0.94  0.09   0.09
```

Every line shows the four answers at that moment. They should become 0, 1, 1
and 0. At first the network answers about 0.5 to everything, and for a few
hundred rounds little seems to happen. Then it finds the solution quickly. The
demo stops when no answer is off by more than 0.1.

### Tests

`dotnet test` ends with this summary. Only the duration changes:

```
Test run summary: Passed!
  total: 25
  failed: 0
  succeeded: 25
  skipped: 0
  duration: 782ms
```

To see the name of every test, use `dotnet test --output Detailed`. This is also
what you get in VS Code. The names say what is tested, for example
`GivesUpOnXorWithoutHiddenLayer`. There is one file per topic in
`Perceptrons.Tests`:

| File | What it tests |
|---|---|
| `BinaryPerceptronTests.cs` | One neuron learns NAND and gives up on XOR |
| `MulticlassPerceptronTests.cs` | Choosing between classes, and moving two of them after a mistake |
| `NetworkTests.cs` | A hidden layer learns XOR, and wrong input is rejected |
| `BackpropagationTests.cs` | The worked example from the picture above, and a comparison with the measured slope |

## Use it in your own project

Copy the `.cs` files in `Perceptrons`, or add a reference to
`Perceptrons.csproj`.

```csharp
using Perceptrons;

var network = new Network(new Random(1), 2, 4, 1);   // 2 inputs, 4 hidden, 1 output

(double[], double[])[] xor = [([0, 0], [0]), ([0, 1], [1]), ([1, 0], [1]), ([1, 1], [0])];
int? rounds = network.Train(xor, maxRounds: 10_000);  // null if it did not succeed

double answer = network.Compute(1, 0)[0];             // close to 1
```

## Good to know

- This is teaching code. It is not fast, and it learns one example at a time.
- Training a `Network` starts from random weights and can get stuck. `Train` has
  a limit and returns `null` when it was not enough. Trying another seed usually
  helps.
- Outputs of `Network` are always between 0 and 1, so scale your expected
  values to that range.
- Do not use one `Network` from several threads at the same time. It remembers
  the latest outputs of every neuron, so the answers would get mixed up.

Developed and tested on Linux with .NET 10.

## History

First written in 2015 and updated in 2026.

## License

[MIT](LICENSE)

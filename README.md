# Neural networks from scratch: from one neuron to backpropagation

These are three small neural networks in C#, written without any libraries. They
are meant for reading: each one adds a single idea to the one before.

| Class | What it does | Trained with |
|---|---|---|
| `BinaryPerceptron` | One neuron that answers yes or no | Perceptron rule |
| `MulticlassPerceptron<T>` | One neuron per class, and the highest score wins | Perceptron rule |
| `Network` | Layers of neurons, where each layer works with the results of the one before | Backpropagation with momentum |

I originally published this on my blog in 2015 and just got around to moving it
to GitHub. To run it, go to [Try it yourself](#try-it-yourself).

Below I explain the three networks one after the other. The program outputs come
from the demo.

## One neuron

A perceptron multiplies every input by a weight, adds up the results together
with a constant called the bias, and says yes if the total is above zero.

![One neuron](docs/perceptron.svg)

If the answer is right, nothing changes. If it is wrong, the weights move a
little towards the right answer:

```csharp
double step = expected ? _learningRate : -_learningRate;
Vector.AddScaled(_weights, inputs, step);
Bias += step;
```

That is enough to learn NAND, which is always 1, except when both inputs are 1.
All numbers start at 0, and every step is 1. In every round the neuron sees all
four examples and corrects its weights after each wrong answer:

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

After six rounds it gets all four right. You can check the last line by hand:
with both inputs at 1 the total is 3 - 2 - 1 = 0. That is not above zero, so the
answer is 0. The other three totals are 3, 2 and 1, so the answer is 1.

## One neuron per class

To choose between more than two answers, take one neuron for each. They work
side by side: they all look at the same inputs, and each gives a score for its
own class. The highest score wins. Here are ten of them with a picture of a 3:

![Ten neurons score the same picture of a 3, and the neuron for 3 wins](docs/multiclass.svg)

The scores are real. They come from the ten neurons that the demo calls
"beginner".

After a mistake, the right class moves towards the inputs, and the class that
was wrongly chosen moves away from them.

### Reading digits

I trained two groups of ten neurons to read the digits 0 to 9, which are
pictures of 5 by 7 pixels. The beginner sees only ten clean digits. The
practised one sees 20,000 pictures, most of them with a few wrong pixels.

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

The table at the end shows what happens when more or fewer pixels are wrong.
Guessing would be right in 10% of the cases. Both groups learn with the same
rule, so the difference comes only from the pictures they learned from. With 8
flipped pixels, more than in any of its lessons, the practised one is still
right in 89% of the cases.

## What one neuron cannot learn

XOR is 1 if exactly one of the two inputs is 1. A single neuron never learns it:

```
2. The same neuron cannot learn XOR
-----------------------------------
Still wrong after 1000 rounds: no straight line separates the two answers.
```

A neuron can only draw one straight line between yes and no, and for XOR no such
line exists. More neurons side by side do not help. With one neuron for 0 and
one for 1, the border between the two is still a straight line.

## A hidden layer

The solution is to let neurons work one after the other. The orange ones in the
middle are the hidden layer. They do not give an answer. They pass their results
on, and the output neurons work only with those results and never see the
inputs.

![Two inputs, a hidden layer of three neurons and two output neurons, with all numbers](docs/network.svg)

The neurons in this picture and in the one with the ten scores are the same kind
of building block. The difference is how they are connected:

| | Side by side | One after the other |
|---|---|---|
| Steps from input to answer | One | Two or more |
| What a neuron does | Scores its own class | Passes its result to the next layer |
| Can learn XOR | No | Yes |
| Class in this project | `MulticlassPerceptron<T>` | `Network` |

You will also find the second kind under the name multilayer perceptron.

## How the hidden layer learns

We know what the output should have been, but not what the hidden neurons should
have done. Backpropagation solves this by passing the error back through the
same weights that carried the values forward. A hidden neuron with a strong
connection to a wrong output gets a large share of the error:

```csharp
double sum = 0;
for (int k = 0; k < next.Errors.Length; k++)
{
    sum += next.Weights[k, n] * next.Errors[k];
}
Errors[n] = sum * Slope(n);
```

The picture above shows one complete step with real numbers. Follow the upper
output. It gave 0.834 and should have given 1, so the difference is 0.166.
Multiplied by the slope of the sigmoid, 0.834 * (1 - 0.834), that gives an error
of 0.023. The weight from the first hidden neuron then grows by
learning rate * error * input = 0.2 * 0.023 * 0.999, from 1.1 to 1.1046.

You can follow all the other numbers with a calculator. The same example is also
a unit test, so the code has to agree with it.

With a hidden layer of four neurons, the network learns XOR:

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

## Two choices: bias and when to learn

Should the neurons have a bias? And should the network learn from every example,
or only when its answer is wrong, like the single neuron does?

I measured it with a network that has two hidden layers of 5 and 6 neurons. For
each combination I trained it on XOR 300 times from different random weights,
for up to 20,000 rounds. I stopped after the first round in which all four
outputs rounded to the right answer. This experiment is not part of the project:

| Bias | Learns from | Not finished | Typical rounds |
|---|---|---:|---:|
| no | wrong answers only | 24 of 300 | 8,158 |
| no | every example | 6 of 300 | 2,784 |
| yes | wrong answers only | 0 of 300 | 3,891 |
| yes | every example | 0 of 300 | 2,774 |

With a bias the network always finished, and learning from every example was
faster. That is why `Network` does both.

The bias matters because of the input (0, 0). Whatever the weights are, zero
times a weight is zero, so without a bias every neuron in the first layer always
gives exactly 0.5 for it.

## Try it yourself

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

### What you should see

The demo prints the four parts that are shown above: NAND, XOR with one neuron,
the digits, and XOR with a hidden layer. The random numbers are the same in
every run, so you should get the same results.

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

One of the tests I can recommend to anyone who writes backpropagation: change a
single weight by a tiny amount, measure how the error changes, and compare that
with what the code calculated. It is in `BackpropagationTests.cs`.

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

Before you do:

- **This is teaching code.** It is not fast, and it learns one example at a
  time.
- **Training a `Network` can get stuck,** because it starts from random weights.
  `Train` has a limit and returns `null` when it was not enough. Trying another
  seed usually helps.
- **Outputs of `Network` are always between 0 and 1,** so scale your expected
  values to that range.
- **Do not use one `Network` from several threads at the same time.** It
  remembers the latest outputs of every neuron, so the answers would get mixed
  up.

I develop and test it on Linux with .NET 10.

## License

[MIT](LICENSE)

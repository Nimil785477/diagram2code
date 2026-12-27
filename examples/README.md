# Examples

All of them can be opened in the app under **Examples**. The results are from version 0.2.0 and were not
corrected.

| Picture | What it shows | What is read |
| --- | --- | --- |
| [![Order](../src/diagram2code/web/static/example-orders.png)](../src/diagram2code/web/static/example-orders.png) | Colours, a database and a loop | Everything: 6 steps, 6 arrows and both answers |
| [![House plant](../src/diagram2code/web/static/example-plant.png)](../src/diagram2code/web/static/example-plant.png) | Shadows and colour gradients, and no arrowheads | Everything: 7 steps, 6 arrows and all four answers. Directions are assumed, and here they are right |
| [![Pen sketch](../src/diagram2code/web/static/example-sketch.png)](../src/diagram2code/web/static/example-sketch.png) | Uneven lines, drawn by a program | All 8 steps and 8 arrows. "Show ID" is read as "Chow ID" |
| [![Paper page](../src/diagram2code/web/static/example-paper.jpg)](../src/diagram2code/web/static/example-paper.jpg) | Real handwriting on squared paper | All 10 steps and 9 arrows. Most words need to be typed again, and one of the two answers beside the arrows is missing |

The paper page is an easy one. On most hand-drawn pages some arrows are wrong or missing, see
[accuracy](../README.md#accuracy). Its writer is not among those the models learned from.

## Where they come from

The first three were made for this project. The paper page is from
[hdBPMN](https://github.com/dwslab/hdBPMN) by Bernhard Schäfer, Han van der Aa, Henrik Leopold and Heiner
Stuckenschmidt, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped and made smaller.

## For the command line

- [`orders.png`](orders.png): the order chart in full size
- [`simple/`](simple/): a picture with a file of labels, for `--labels`

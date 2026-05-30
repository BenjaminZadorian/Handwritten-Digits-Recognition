package coursework;
//------------------------------ MLP Algorithm ------------------------------

class MLP implements AlgorithmModel {
	
	private class Node {
		double[] weights;
		double value;
		double bias;
		double delta;
		
		public Node (int previousLayerSize) {
			weights = new double[previousLayerSize];
			bias = Math.random() / 100;
			value = 0;
			
			// generate random small numbers for the weights at the creation of every neuron
			for (int i = 0; i < previousLayerSize; i++) {
				weights[i] = Math.random() / 100;
			}
			
		}
	}
	
	private class Layer {
		Node[] nodes;
		int size;
		
		// init a layer with an array of the size of nodes
		public Layer(int size, int previousLayerSize) {
			this.size = size;
			nodes = new Node[this.size];
			
			for (int nodeIterator = 0; nodeIterator < size; nodeIterator++) {
			    nodes[nodeIterator] = new Node(previousLayerSize);
			}

			
		}
	}
	
	private int[][] testSet;
	private int[][] trainingSet;
	
	private int[] testSetResults;
	private int[] trainingSetResults;
	
	private int INPUT_SIZE;
	private int HIDDEN_SIZE;
	private int OUTPUT_SIZE = 10;
	// have this so i don't hardcode values
	private int LAYER_COUNT;
	private double LEARNING_RATE;
	private int DATA_SET_RUNS;
	
	// network of layers
	Layer[] layers; // 0 = input layer, 1 = hidden layer, 2 = output layer
	
	public MLP (int input_size, int hidden_size, int layer_count, double learning_rate, int dataSetRuns, int[][] testSet, int[][] trainingSet, int[] testSetResults, int[] trainingSetResults) {
		this.INPUT_SIZE = input_size;
		this.HIDDEN_SIZE = hidden_size;
		this.LAYER_COUNT = layer_count;
		this.LEARNING_RATE = learning_rate;
		this.DATA_SET_RUNS = dataSetRuns;
		
	
		this.testSet = testSet;
		this.trainingSet = trainingSet;
		this.testSetResults = testSetResults;
		this.trainingSetResults = trainingSetResults;
		
		this.layers = new Layer[LAYER_COUNT];
		
		layers[0] = new Layer(INPUT_SIZE, 0);
		layers[1] = new Layer(HIDDEN_SIZE, INPUT_SIZE);
		layers[2] = new Layer(OUTPUT_SIZE, HIDDEN_SIZE);
		
	}
	
	private double Sigmoid(double x) {
		return 1 / (1 + Math.pow(Math.E, - x));
	}
	
	// goes through all 64 inputs of an entry in the csv data and sets that to the values of the input nodes
	// layer[0] is from the csv data -> input layer
	private void InitInputNodes(int[] dataIndex) {
		for (int nodeIterator = 0; nodeIterator < layers[0].nodes.length; nodeIterator++) {
			// potentially need to add a " / 16.0" to the end of this
			layers[0].nodes[nodeIterator].value = dataIndex[nodeIterator] / 16.0;
		}
	}

	private void WeightedSum(int layerIndex) {
		Layer previousLayer = layers[layerIndex - 1];
		Layer currentLayer = layers[layerIndex];
		
		// un-activated outputs from the hidden layer to the output layer
		double[] outputs = new double[currentLayer.nodes.length];
				
		for (int nodeIterator = 0; nodeIterator < currentLayer.nodes.length; nodeIterator++) {
			double weightedSum = 0;
			for (int previousNodeIterator = 0; previousNodeIterator < previousLayer.nodes.length; previousNodeIterator++) {
				weightedSum += previousLayer.nodes[previousNodeIterator].value * currentLayer.nodes[nodeIterator].weights[previousNodeIterator]; 
			}
			weightedSum += currentLayer.nodes[nodeIterator].bias;
			outputs[nodeIterator] = weightedSum;	
			// Use sigmoid for all layers but the output layer

		}
		
		if (layerIndex == (LAYER_COUNT - 1)) {
			// apply softmax
			double[] finalOutputs = Softmax(outputs);
			for (int outputIterator = 0; outputIterator < currentLayer.nodes.length; outputIterator++) {
				currentLayer.nodes[outputIterator].value = finalOutputs[outputIterator];
			}
		} else {
			for (int sigIterator = 0; sigIterator < currentLayer.nodes.length; sigIterator++) {
				currentLayer.nodes[sigIterator].value = Sigmoid(outputs[sigIterator]);
			}
		}
	}
	
	private double[] Softmax(double[] baseOutputs) {
		double max = Double.NEGATIVE_INFINITY;
		// set a max to subtract so the softmax doesnt go too far out of bounds
		for (double value : baseOutputs) {
			if (value > max) {
				max = value;
			}
		}
		
		double softmaxSum = 0;
		
		double[] softmaxOutputs = new double[baseOutputs.length];
		
		// get the sum of all exponents from the outputs
		for (int exponentIterator = 0; exponentIterator < baseOutputs.length; exponentIterator++) {
			softmaxOutputs[exponentIterator] = Math.exp(baseOutputs[exponentIterator] - max);
			softmaxSum += softmaxOutputs[exponentIterator];
		}
		
		for (int divideIterator = 0; divideIterator < baseOutputs.length; divideIterator++) {
			softmaxOutputs[divideIterator] /= softmaxSum;
		}
		
		return softmaxOutputs;	
	}
	
	private void ShuffleTrainingData() {
		// use random index to shuffle the data, so its more likely to learn rather than remember
	    java.util.Random rand = new java.util.Random();

	    for (int trainingIterator = trainingSet.length - 1; trainingIterator > 0; trainingIterator--) {

	        int randomIndex = rand.nextInt(trainingIterator + 1);

	        int[] tempTraining = trainingSet[trainingIterator];
	        trainingSet[trainingIterator] = trainingSet[randomIndex];
	        trainingSet[randomIndex] = tempTraining;
	        
	        int tempResult = trainingSetResults[trainingIterator];
	        trainingSetResults[trainingIterator] = trainingSetResults[randomIndex];
	        trainingSetResults[randomIndex] = tempResult;
	    }
	}

	
	private int GetPredictedResult(double[] softmaxResults) {
		int predictedResult = 0;
		double highestChance = Double.NEGATIVE_INFINITY;
		
		for (int maxIterator = 0; maxIterator < softmaxResults.length; maxIterator++) {
			if (softmaxResults[maxIterator] > highestChance) {
				highestChance = softmaxResults[maxIterator];
				predictedResult = maxIterator;
			}
		}
		return predictedResult;
	}
	
	private void BackPropagation(int actualResult) {
		// create 0-9 array with the predicated at 1.0, rest at 0
		double[] targetResults = new double[OUTPUT_SIZE];
		targetResults[actualResult] = 1.0;
		
		// get the difference between the predicted and the target (the delta) - changes the output layer
		for (int deltaIterator = 0; deltaIterator < OUTPUT_SIZE; deltaIterator++) {
			layers[LAYER_COUNT - 1].nodes[deltaIterator].delta = layers[LAYER_COUNT - 1].nodes[deltaIterator].value - targetResults[deltaIterator];
		}
		
		// get delta for the hidden layer
		for (int deltaIterator = 0; deltaIterator < layers[LAYER_COUNT - 2].nodes.length; deltaIterator++) {
			double deltaSum = 0;
			
			// go over all the output nodes and sum their delta's and how much the weight contributes to it
			for (int outputIterator = 0; outputIterator < layers[LAYER_COUNT - 1].nodes.length; outputIterator++) {
				
				// times the delta of an output node, by the weight from the current hidden node to that output node
				deltaSum += layers[LAYER_COUNT - 1].nodes[outputIterator].delta * layers[LAYER_COUNT - 1].nodes[outputIterator].weights[deltaIterator];
			}
			
			// this sets the delta of the hidden node to be the sum of all delta output values x the derivative of the sigmoid function
			// this is so it knows how much to move the weights by and how much that will effect the output of the hidden node
			layers[LAYER_COUNT - 2].nodes[deltaIterator].delta = deltaSum * (layers[LAYER_COUNT - 2].nodes[deltaIterator].value * (1 - layers[LAYER_COUNT - 2].nodes[deltaIterator].value));	
		}
		
		// update all weights
		for (int layerIndex = 1; layerIndex < LAYER_COUNT; layerIndex++) {
			for (int nodeIterator = 0; nodeIterator < layers[layerIndex].nodes.length; nodeIterator++) {
				for (int weightIterator = 0; weightIterator < layers[layerIndex].nodes[nodeIterator].weights.length; weightIterator++) {
					double previousOutput = layers[layerIndex - 1].nodes[weightIterator].value;
					
					// update the current layers weights by the previous layers outputs
					layers[layerIndex].nodes[nodeIterator].weights[weightIterator] -= LEARNING_RATE * layers[layerIndex].nodes[nodeIterator].delta * previousOutput;
				}
				// update the current node bias by the delta
				layers[layerIndex].nodes[nodeIterator].bias -= LEARNING_RATE * layers[layerIndex].nodes[nodeIterator].delta;
			}
		}
		
	}
	
	@Override
	public double GetTwoFoldAccuracy(int dataSetDepth) {
		System.out.println("Running MLP");
		System.out.println("-------------------");
		int correct = 0;
		
		// Training
		for (int trainingRuns = 0; trainingRuns < this.DATA_SET_RUNS; trainingRuns++) {
			
		    // Shuffle training data every run of the data
		    ShuffleTrainingData();
			
			for (int trainingRow = 0; trainingRow < dataSetDepth; trainingRow++) {
				
				InitInputNodes(trainingSet[trainingRow]);
				
				// get the forward pass of all the layers for this data entry
				for (int layerIndex = 1; layerIndex < LAYER_COUNT; layerIndex++) {
					WeightedSum(layerIndex);
				}
				
				// fill an array with the softmax values
				double[] predictedOutput = new double[layers[LAYER_COUNT - 1].nodes.length];
				for (int outputIterator = 0; outputIterator < predictedOutput.length; outputIterator++) {
					predictedOutput[outputIterator] = layers[LAYER_COUNT - 1].nodes[outputIterator].value;
				}
				
				int actualResult = trainingSetResults[trainingRow];
				
				// call backprop
				BackPropagation(actualResult);
			}
		}
		
		// Testing
		for (int testRow = 0; testRow < dataSetDepth; testRow++) {
				InitInputNodes(testSet[testRow]);
				
				// get forward pass
			for (int layerIndex = 1; layerIndex < LAYER_COUNT; layerIndex++) {
				WeightedSum(layerIndex);
			}
			
			// fill array with the softmax values
			double [] predictedOutput = new double[layers[LAYER_COUNT - 1].nodes.length];
			
			
			for (int outputIterator = 0; outputIterator < predictedOutput.length; outputIterator++) {
				predictedOutput[outputIterator] = layers[LAYER_COUNT - 1].nodes[outputIterator].value;
			}
			
			// get predicted result
			int predictedResult = GetPredictedResult(predictedOutput);
			
			int actualResult = testSetResults[testRow];
			
	        if (predictedResult == actualResult) {
	            correct++;
	        }
		}
		
		System.out.println("Result: " + correct + "/" + dataSetDepth);

	    return (correct * 100.0) / dataSetDepth;
	}
	
}
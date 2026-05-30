package coursework;


//------------------------------ Euclidean Distance Algorithm ------------------------------

class EuclideanDistance implements AlgorithmModel{
	
	private int[][] testSet;
	private int[][] trainingSet;
	
	private int[] testSetResults;
	private int[] trainingSetResults;
	
	public EuclideanDistance(int[][] testSet, int[][] trainingSet, int[] testSetResults, int[] trainingSetResults) {
		this.testSet = testSet;
		this.trainingSet = trainingSet;
		this.testSetResults = testSetResults;
		this.trainingSetResults = trainingSetResults;
	}
	
	private double CalculateDistance(int[] testSet, int[] trainingSet) {
		double sum = 0;
		for (int i = 0; i < testSet.length; i++) {
			double difference = testSet[i] - trainingSet[i];
			sum += difference * difference;
		}
		
		return Math.sqrt(sum);
	}
	
	private double NearestNeighbor(int dataSetDepth) {
		// counts amount of correct identifications
		int correct = 0;
		
		for (int testIterator = 0; testIterator < dataSetDepth; testIterator++) {
			double bestDistance = -1; // default value is that none are close at all.  Also means something can be identical too if with distance 0
			int bestDistanceIndex = -1; //default is that there is no best index yet
			
			// this counts the looping inside the trainingSet csv array
			for (int trainingIterator = 0; trainingIterator < dataSetDepth; trainingIterator++) {
				
				
				double currentDistance = CalculateDistance(testSet[testIterator], trainingSet[trainingIterator]);
				
				// sets initial values + checks if the new value is the best value
				if (trainingIterator == 0 || currentDistance < bestDistance) {
					bestDistance = currentDistance;
					bestDistanceIndex = trainingIterator;
				}
			}
			
	        int predicted = trainingSetResults[bestDistanceIndex];
	        int actual = testSetResults[testIterator];
	        
	        if (predicted == actual) {
	        	correct++;
	        }
		}	
		
		System.out.println("Result: " + correct + "/" + dataSetDepth);
		
     return (correct * 100.0) / dataSetDepth;
	}

	@Override
	public double GetTwoFoldAccuracy(int dataSetDepth) {
		System.out.println("Running Euclidean Distance");
		System.out.println("-------------------");
		return NearestNeighbor(dataSetDepth);
	}
}

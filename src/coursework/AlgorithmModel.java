package coursework;

public interface AlgorithmModel {
	// empty function to be inherited and overwritten for each algorithm
	double GetTwoFoldAccuracy(int dataSetDepth);
	
	// function to get the time of each algorithms execution
	default double GetTimedAccuracy(int dataSetDepth) {
		
		long start = System.nanoTime();
		
		double accuracy = GetTwoFoldAccuracy(dataSetDepth);
		
		long end = System.nanoTime();
		
		long duration = end - start;
		
		// print the nanoseconds converted into seconds
		System.out.println("Time Taken per fold:");
		System.out.println(duration / 1000000000.0);
		System.out.println("-------------------");
		return accuracy;
		
	}
	
}

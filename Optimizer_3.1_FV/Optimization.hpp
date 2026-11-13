// Class that optimizes the Initial Solution
// June 5, 2020 -> Creation. Implements VND based on Lamghari et al. 2014


#ifndef Optimization_hpp
#define Optimization_hpp

#pragma once
#include <forward_list>
#include <vector>
#include "ProcessingOptimizer.hpp"
#include "DataStructures.hpp"

class Optimization{
private:
	DataStructures* Data;

	ProcessingOptimizer* ProcessingOptimizerInstance;

	// ANC (Adaptive Neighbourhood Control) parameters
	double ANC_alpha0;
	double ANC_epsilon;
	std::vector<int> r_Exchange;
	std::vector<int> r_ShiftAfter;
	std::vector<int> r_ShiftBefore;

public:
	// Constructor
	Optimization(DataStructures*, ProcessingOptimizer*);
	void GetOptimizedSolution(bool isRerun = false);

	void RedistributeEmptyPeriods();

	void MakePostponableMineBlockList(int, std::forward_list<MineBlock*>&);

	void MakeExpeditableMineBlockList(int, std::forward_list<MineBlock*>&);

	double TestShiftBefore(MineBlock&, ProcessingOptimizer&);
	double TestShiftBeforeTo(MineBlock&, ProcessingOptimizer&, int);
	int BestEarlierPeriod(MineBlock&, ProcessingOptimizer&);

	void ExecuteShiftBefore(MineBlock&);

	double TestExchange(MineBlock&, MineBlock&, ProcessingOptimizer&);

	void ExecuteExchange(MineBlock&, MineBlock&);

	double TestShiftAfter(MineBlock&, ProcessingOptimizer&);

	void ExecuteShiftAfter(MineBlock&);

	//void ComputeTransferredScenarioRockAndMetalTonnages (GradeToRockAndMetalTonnageMapList&, MineBlockSet&);

	//void DecrementDownstreamData (int, GradeToRockAndMetalTonnageMapList&);

	//void IncrementDownstreamData (int, GradeToRockAndMetalTonnageMapList&);

	//void CleanDownstreamData(int);

	//void IncrementDownstreamData (int, std::vector<ScenarioBlock>&);

	//void DecrementDownstreamData (int, std::vector<ScenarioBlock>&);

};

#endif	/* Optimization_hpp */

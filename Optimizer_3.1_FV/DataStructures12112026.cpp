#include <iostream>
#include <string>
#include <math.h>
#include "DataStructures.hpp"

DataStructures::DataStructures(){}

void DataStructures::Initializing(){

	this->NPV = 0;
	this->GlobalOptimizedNPV = 0;

	this->ExpectedMiningCost = 0;

	this->TotalDurationDW = 0;
	this->TotalDurationSM = 0;
	this->TotalDurationCopy = 0;

	// Remember that the first period is 0, that's why the FOR is until NumberOfPeriods-1
	for (int Period = 0; Period <= stoi(this->Configuration["NumberOfPeriods"]); Period++){
		if (Period < stoi(this->Configuration["NumberOfPeriods"])){
			this->MaximumMiningTonnageOfPeriod.push_back (stof(this->Configuration["MiningCapacity"]));
			this->MiningTonnageOfPeriod.push_back (0.0);
		}
		MineBlockSet NewMineBlockSet;
		
		this->BlocksInPeriod.insert (this->BlocksInPeriod.begin(), NewMineBlockSet);
		// ############################################# Actualizado: matheurística ############################################
		// Inicializa los atributos que serán utilizados por el ProcessingOptimizer.
		// El valor del procesamiento de cada período comienza en 0 (incluido el período ficticio
		// 'NumberOfPeriods', cuyo valor descontado al infinito es siempre 0).
		this->GlobalValueEachPeriod.push_back(0);
		this->GlobalNumberOfBlocksPerRockType.push_back(std::vector <std::vector <int>>());
		this->GlobalEnoughTypeRocksForMixing.push_back(std::vector <bool>());
		for (int Scenario = 0; Scenario < stoi(this->Configuration["NumberOfScenarios"]); Scenario++){
			int numRockTypes = stoi(this->Configuration["NumberOfRockTypes"]);
			this->GlobalNumberOfBlocksPerRockType[Period].push_back(std::vector <int>(numRockTypes, 0));
			this->GlobalEnoughTypeRocksForMixing[Period].push_back(false);
		}
		// ######################################################################################################################
	}

	// Both BlocksInPeriod and ExtractionPeriodOfBlock are initializing consifering a 'NumberOfPeriods + 1'
	for (TripleIndexToBlockMap::iterator XIterator = this->OreBody.begin(); XIterator != this->OreBody.end(); ++XIterator) {
		for (DoubleIndexToBlockMap::iterator YIterator = XIterator->second.begin(); YIterator !=  XIterator->second.end(); ++YIterator) {
			for (IndexToBlockMap::iterator ZIterator = YIterator->second.begin(); ZIterator !=  YIterator->second.end(); ++ZIterator) {
				// Se pregunta si el bloque pertenece al UPL
				std::unordered_set <int>::const_iterator got = this->ConsecutivePositions.find((&ZIterator->second)->ConsecutivePosition);
				if (got != this->ConsecutivePositions.end()){
					// Dado que es parte del UPL, entonces se agrega al período ficticio y se establecen las relaciones correspondientes.
					this->BlocksInPeriod[stoi(this->Configuration["NumberOfPeriods"])].insert(&ZIterator->second);
				}
				
				this->ExtractionPeriodOfBlock[&ZIterator->second] = stoi(this->Configuration["NumberOfPeriods"]);
				this->LastestImmediatePredecessorPeriodOfBlock[&ZIterator->second] = 0;
				this->EarliestImmediateSuccessorPeriodOfBlock[&ZIterator->second] = stoi(this->Configuration["NumberOfPeriods"]);
			}
		}
	}
}

std::map <std::string, std::string>* DataStructures::GetConfiguration(){
	return (&this->Configuration);
}

// Este método debe ser cambiado en algún momento, dado que no se está calculando bien el costo.
// Si todos los bloques tienen el mismo tamaño, entonces funciona. En caso contrario, no.
void DataStructures::CalculateExpectedCostOfMiningBlockInPeriod(MineBlock* mineBlock){
	double AverageRockTonnage = 0;
	for (int Scenarios = 0; Scenarios < mineBlock->ScenarioVector.size(); Scenarios++){
		AverageRockTonnage += mineBlock->ScenarioVector[Scenarios].RockTonnage;
	}
	if (AverageRockTonnage != 0){
		AverageRockTonnage = AverageRockTonnage / mineBlock->ScenarioVector.size();
	}
	for (int Period=0; Period <= stoi(this->Configuration["NumberOfPeriods"]); Period++){
		if (mineBlock->ExpectedCostOfMiningBlockInPeriod.size() == stoi(this->Configuration["NumberOfPeriods"])){
			if (Period < stoi(this->Configuration["NumberOfPeriods"])){
				mineBlock->ExpectedCostOfMiningBlockInPeriod[Period] = (AverageRockTonnage * stof(this->Configuration["MiningCost"])) / (pow (1 + stof(this->Configuration["AnnualDiscountRate"]), Period));
			} else {
				mineBlock->ExpectedCostOfMiningBlockInPeriod[Period] = 0.0;
			}
		} else {
			if (Period < stoi(this->Configuration["NumberOfPeriods"])){
				mineBlock->ExpectedCostOfMiningBlockInPeriod.push_back ((AverageRockTonnage * stof(this->Configuration["MiningCost"])) / (pow (1 + stof(this->Configuration["AnnualDiscountRate"]), Period)));
			} else {
				mineBlock->ExpectedCostOfMiningBlockInPeriod.push_back (0.0);
			}
		}
	}
}

double DataStructures::GetRockTonnageOfMineBlock(MineBlock* mineBlock){
	double AverageRockTonnage = 0;
	for (int Scenarios = 0; Scenarios < mineBlock->ScenarioVector.size(); Scenarios++){
		AverageRockTonnage += mineBlock->ScenarioVector[Scenarios].RockTonnage;
	}
	if (AverageRockTonnage != 0){
		AverageRockTonnage = AverageRockTonnage / mineBlock->ScenarioVector.size();
	}
	return (AverageRockTonnage);
}

std::vector <double>* DataStructures::GetMaximumMiningTonnageOfPeriod(){
	return (&this->MaximumMiningTonnageOfPeriod);
}

std::vector <double>* DataStructures::GetMiningTonnageOfPeriod(){
	return (&this->MiningTonnageOfPeriod);
}

TripleIndexToBlockMap* DataStructures::GetOreBody(){
	return (&this->OreBody);
}

MineBlockSetVector* DataStructures::GetBlocksInPeriod(){
	return (&this->BlocksInPeriod);
}

std::map <MineBlock*, int>* DataStructures::GetExtractionPeriodOfBlock(){
	return (&this->ExtractionPeriodOfBlock);
}

std::map <MineBlock*, int>* DataStructures::GetLastestImmediatePredecessorPeriodOfBlock(){
	return (&this->LastestImmediatePredecessorPeriodOfBlock);
}

std::map <MineBlock*, int>* DataStructures::GetEarliestImmediateSuccessorPeriodOfBlock(){
	return (&this->EarliestImmediateSuccessorPeriodOfBlock);
}

double* DataStructures::GetExpectedMiningCost(){
	return (&this->ExpectedMiningCost);
}

double* DataStructures::GetNPV(){
	return (&this->NPV);
}

std::unordered_set <int>* DataStructures::GetConsecutivePositions(){
	return(&this->ConsecutivePositions);
}

// ##################################### Actualizado: matheurística ##########################################

double* DataStructures::GetGlobalOptimizedNPV(){
	return (&this->GlobalOptimizedNPV);
}

std::vector <double>* DataStructures::GetGlobalValueEachPeriod(){
	return (&this->GlobalValueEachPeriod);
}

std::vector <std::vector <std::vector <int>>>* DataStructures::GetGlobalNumberOfBlocksPerRockType(){
	return (&this->GlobalNumberOfBlocksPerRockType);
}

std::vector <std::vector <bool>>* DataStructures::GetGlobalEnoughTypeRocksForMixing(){
	return (&this->GlobalEnoughTypeRocksForMixing);
}

// ##########################################################################################################

double* DataStructures::GetTotalDurationDW(){
	return (&this->TotalDurationDW);
}

double* DataStructures::GetTotalDurationSM(){
	        return (&this->TotalDurationSM);
}

double* DataStructures::GetTotalDurationCopy(){
	        return (&this->TotalDurationCopy);
}

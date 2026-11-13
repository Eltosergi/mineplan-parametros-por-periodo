#include "Optimization.hpp"
#include "ProcessingOptimizer.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>

// INSTRUMENTACION GLOBAL - Contadores para TestShiftBefore
static int sbTotalCalls = 0;
static int sbLimitHits = 0;
static int sbTonnageExits = 0;
static int sbTestCalls = 0;
static int sbMaxChain = 0;
static long long sbTotalComparisons = 0;



Optimization::Optimization(DataStructures *data,
                           ProcessingOptimizer *processingOptimizerInstance) {
  this->Data = data;
  this->ProcessingOptimizerInstance = processingOptimizerInstance;

  if ((*(*this->Data).GetConfiguration()).find("ANC_alpha0") !=
      (*(*this->Data).GetConfiguration()).end()) {
    this->ANC_alpha0 = stof((*(*this->Data).GetConfiguration())["ANC_alpha0"]);
    this->ANC_epsilon =
        stof((*(*this->Data).GetConfiguration())["ANC_epsilon"]);
  } else {
    this->ANC_alpha0 = 1.0;
    this->ANC_epsilon = 0.0;
  }
}

void Optimization::GetOptimizedSolution() {

  std::cout << "->Optimizing the solution....." << std::endl;

  // Reset contadores de instrumentación para cada corrida
  sbTotalCalls = 0;
  sbLimitHits = 0;
  sbTonnageExits = 0;
  sbTestCalls = 0;
  sbMaxChain = 0;
  sbTotalComparisons = 0;
  time_t Inicio, Termino;
  double TotalTimeExchange = 0.0;
  double TotalTimeShiftAfter = 0.0;
  double TotalTimeShiftBefore = 0.0;
  auto GlobalStart = std::chrono::high_resolution_clock::now();
  double CandidateObjectiveValue, TestObjectiveValue;
  int PassesWithoutImprovement = 0, MaximumPassesWithoutImprovement = 3;

  // Cálculo del límite dinámico proporcional
  int numPeriods = stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]);
  int totalBlocks = 0;
  for (int p = 0; p <= numPeriods; p++)
    totalBlocks += (*(*this->Data).GetBlocksInPeriod())[p].size();
  int MaxValidationLimit = std::max(500, (totalBlocks / numPeriods) * 2 / 3);
  if ((*(*this->Data).GetConfiguration()).count("MaxShiftBeforeComparisons")) {
    MaxValidationLimit =
        stoi((*(*this->Data).GetConfiguration())["MaxShiftBeforeComparisons"]);
  }
  int DynamicLimit = MaxValidationLimit;
  int tries = 0;

  // === ANC por Fases ===
  // Fase 1 (Estructural): alpha=1.0 siempre. El VND necesita ver TODO el
  // vecindario para tomar las decisiones correctas de alto impacto.
  // Fase 2 (Refinamiento): ANC activo con shuffle. Una vez que la solución
  // está en la montaña correcta, el submuestreo aleatorio acelera el pulido.
  bool ancRefinementPhase = false;
  double npvAtCycleStart = 0.0;
  double ANC_PHASE_THRESHOLD =
      0.01; // 1% de mejora mínima para seguir en Fase 1
  bool SolutionHasImproved, SolutionHasImprovedInCurrentNeighbourhood;
  bool VisitNeighbourhood1 = true, VisitNeighbourhood2 = true,
       VisitNeighbourhood3 = true;
  std::vector<bool> VisitPeriodInNeighbourhood1(
      stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) + 1, true),
      VisitPeriodInNeighbourhood2(
          stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) + 1,
          true),
      VisitPeriodInNeighbourhood3(
          stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) + 1,
          true);

  // Initialization of ANC counters (kept for reset logic compatibility)
  int numPeriods_anc =
      stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) + 1;
  this->r_Exchange.assign(numPeriods_anc, 0);
  this->r_ShiftAfter.assign(numPeriods_anc, 0);
  this->r_ShiftBefore.assign(numPeriods_anc, 0);

  // ANC decreciente: contador de ciclo externo.
  // Solo crece entre ciclos VND completos, nunca dentro del inner do-while.
  // alpha = max(ANC_alpha0, 1.0 / (1+ANC_epsilon)^ancDecayStep)
  int ancDecayStep = 0;

  std::forward_list<MineBlock *> PostponableMineBlockList,
      ExpeditableMineBlockList;
  MineBlock *CandidateBlock, *CandidateBlock2;

  // ProcessingOptimizer objects for being used by threads
  int NumberOfThreads =
      stoi((*(*this->Data).GetConfiguration())["NumberOfThreads"]) - 1;
  if (NumberOfThreads < 0) {
    std::cout << "Abort: The number of threads cannot be less than 1."
              << std::endl;
    exit(-1);
  }
  std::vector<ProcessingOptimizer *> ProcessingOptimizerThreadVector;
  for (int ThreadNumber = 0; ThreadNumber < NumberOfThreads; ThreadNumber++) {
    ProcessingOptimizerThreadVector.push_back(
        new ProcessingOptimizer(this->Data));
    //(ProcessingOptimizerThreadVector.back())->NPV();
  }

  do {
    SolutionHasImproved = false;
    npvAtCycleStart = (*(*this->Data).GetNPV());
    // Exchange
    if (VisitNeighbourhood1) {
      std::cout << "  ->Entering Exchange Neighbourhood....." << std::endl;
      VisitNeighbourhood1 = false;
      time(&Inicio);

      int exchangePass = 0;
      do { // Beging of the While (SolutionHasImprovedInCurrentNeighbourhood)
        exchangePass++;
        SolutionHasImprovedInCurrentNeighbourhood = false;

        // In this case the range is until 'NumberOfPeriod - 1', because we are
        // optimizing the solution; we don't considered the time beyond.
        for (int PeriodIndex = 0;
             PeriodIndex <
             stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]);
             PeriodIndex++) {
          std::cerr << "\r[Progreso] Exchange - Periodo: " << PeriodIndex << "/"
                    << numPeriods << "   " << std::flush;
          if (VisitPeriodInNeighbourhood1[PeriodIndex]) {
            std::cout << "Exchange -> Period: " + std::to_string(PeriodIndex)
                      << std::endl;
            // time(&Inicio);
            CandidateObjectiveValue = -std::numeric_limits<double>::infinity();
            this->MakePostponableMineBlockList(PeriodIndex,
                                               PostponableMineBlockList);
            this->MakeExpeditableMineBlockList(PeriodIndex + 1,
                                               ExpeditableMineBlockList);

            std::vector<MineBlock *> postBlocks(
                PostponableMineBlockList.begin(),
                PostponableMineBlockList.end());
            std::vector<MineBlock *> expBlocks(ExpeditableMineBlockList.begin(),
                                               ExpeditableMineBlockList.end());
            int totalPairs = postBlocks.size() * expBlocks.size();

            // A1: alpha por fases
            // Fase estructural: alpha=1.0 (evaluar todo)
            // Fase refinamiento: ANC con alpha creciente + shuffle
            double alpha;
            if (!ancRefinementPhase) {
              alpha = 1.0;
            } else {
              alpha = std::min(1.0, ANC_alpha0 * std::pow(1.0 + ANC_epsilon, r_Exchange[PeriodIndex]));
              r_Exchange[PeriodIndex]++;
              // Shuffle en fase de refinamiento
              static thread_local std::mt19937 rand_engine(std::random_device{}());
              std::shuffle(postBlocks.begin(), postBlocks.end(), rand_engine);
              std::shuffle(expBlocks.begin(), expBlocks.end(), rand_engine);
            }

            // C para Exchange escala sobre el espacio de pares
            int C = (totalPairs > 0)
                        ? std::max(1, (int)std::ceil(totalPairs * alpha))
                        : 0;

            std::atomic<int> nextPairIndex(0);
            int targetPairs = std::min(C, totalPairs);

            int totalWorkers = NumberOfThreads + 1;
            std::vector<double> bestObjVec(
                totalWorkers, -std::numeric_limits<double>::infinity());
            std::vector<MineBlock *> bestB1Vec(totalWorkers, nullptr);
            std::vector<MineBlock *> bestB2Vec(totalWorkers, nullptr);

            auto workerFunc = [&](int t) {
              ProcessingOptimizer *opt =
                  (t < NumberOfThreads) ? ProcessingOptimizerThreadVector[t]
                                        : this->ProcessingOptimizerInstance;
              while (true) {
                int idx = nextPairIndex.fetch_add(1);
                if (idx >= targetPairs)
                  break;

                int i1 = idx / expBlocks.size();
                int i2 = idx % expBlocks.size();
                MineBlock *b1 = postBlocks[i1];
                MineBlock *b2 = expBlocks[i2];

                double obj = this->TestExchange(
                    (*(*this->Data)
                          .GetOreBody())[b1->XIndex][b1->YIndex][b1->ZIndex],
                    (*(*this->Data)
                          .GetOreBody())[b2->XIndex][b2->YIndex][b2->ZIndex],
                    *opt);

                if (obj != -std::numeric_limits<double>::infinity() &&
                    obj >= bestObjVec[t]) {
                  bestObjVec[t] = obj;
                  bestB1Vec[t] = b1;
                  bestB2Vec[t] = b2;
                }
              }
            };

            std::vector<std::thread> workers;
            for (int t = 0; t < NumberOfThreads; t++) {
              workers.emplace_back(workerFunc, t);
            }
            workerFunc(NumberOfThreads); // Main thread work

            for (auto &w : workers) {
              w.join();
            }

            for (int t = 0; t < totalWorkers; t++) {
              if (bestObjVec[t] != -std::numeric_limits<double>::infinity() &&
                  bestObjVec[t] >= CandidateObjectiveValue) {
                CandidateObjectiveValue = bestObjVec[t];
                CandidateBlock = bestB1Vec[t];
                CandidateBlock2 = bestB2Vec[t];
              }
            }

            // If candidate solution supercedes incumbent, then candidate
            // becomes the new incumbent

            //std::cout << "CandidateObjectiveValue: " << std::to_string(CandidateObjectiveValue) << std::endl;
            //std::cout << "CandidateObjectiveValue: " << std::to_string(CandidateObjectiveValue) << " NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
            if (CandidateObjectiveValue >= (*(*this->Data).GetNPV())) {

              //std::cout << "CandidateObjectiveValue: " << std::to_string(CandidateObjectiveValue) << " NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
              if ((CandidateObjectiveValue - (*(*this->Data).GetNPV())) >
                  (*(*this->Data).GetNPV()) * 0.000001) {
                //std::cout << "Entro" << std::endl;
                SolutionHasImproved = true;
                SolutionHasImprovedInCurrentNeighbourhood = true;

                std::cout << "Exchange de: " << (*CandidateBlock).XIndex
                          << " - " << (*CandidateBlock).YIndex << " - "
                          << (*CandidateBlock).ZIndex
                          << " y: " << (*CandidateBlock2).XIndex << " - "
                          << (*CandidateBlock2).YIndex << " - "
                          << (*CandidateBlock2).ZIndex << std::endl;
                std::cout << "Valor Antes: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
                std::cout << "Valor Despues: " +
                                 std::to_string(CandidateObjectiveValue)
                          << std::endl;
                //tries++;
                //if (tries == 3) exit (-1);
                (*(*this->Data).GetNPV()) = CandidateObjectiveValue;
              }

              //std::cout << "Valor Antes NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
              this->ExecuteExchange(*CandidateBlock, *CandidateBlock2,
                                    ProcessingOptimizerThreadVector);
              VisitNeighbourhood2 = true;
              VisitNeighbourhood3 = true;
              if (PeriodIndex > 0) {
                VisitPeriodInNeighbourhood1[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood2[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood3[PeriodIndex - 1] = true;
              }
              VisitPeriodInNeighbourhood1[PeriodIndex] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex] = true;
              VisitPeriodInNeighbourhood1[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex + 1] = true;
            } else {
              VisitPeriodInNeighbourhood1[PeriodIndex] = false;
            }
          }
          time(&Termino);
          //std::cout << "    Period Time: " << difftime (Termino, Inicio) << " s" << std::endl;
        } // End For PeriodIndex
      } while (SolutionHasImprovedInCurrentNeighbourhood);
      time(&Termino);

      std::cerr << "\r                                                         "
                   "      \r"
                << std::flush;
      std::cout << "    OK - Time: " << difftime(Termino, Inicio) << " s."
                << std::endl;
      TotalTimeExchange += difftime(Termino, Inicio);
    } // End of the If (VisitNeighbourhood1)

    // Shift-After
    if (VisitNeighbourhood2) {
      std::cout << "  ->Entering Shift-After Neighbourhood....." << std::endl;
      VisitNeighbourhood2 = false;
      time(&Inicio);

      int shiftAfterPass = 0;
      do { // Begin of the While (SolutionHasImprovedInCurrentNeighbourhood)
        shiftAfterPass++;
        SolutionHasImprovedInCurrentNeighbourhood = false;
        double TestObjectiveValue;
        //double TestObjectiveValueThread;
        MineBlock *PreCandidateBlock;
        //MineBlock* PreCandidateBlockThread;

        for (int PeriodIndex =
                 stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) -
                 1;
             PeriodIndex >= 0; PeriodIndex--) {
          std::cerr << "\r[Progreso] Shift-After - Periodo: " << PeriodIndex
                    << "/" << numPeriods << "   " << std::flush;
          if (VisitPeriodInNeighbourhood2[PeriodIndex]) {
            std::cout << "Shift-After -> Period: " + std::to_string(PeriodIndex)
                      << std::endl;

            // ANC coverage calculation: N = blocks in this period; C >= 1 when
            // N > 0
            int N = (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].size();
            // A1: alpha por fases
            double alpha;
            if (!ancRefinementPhase) {
              alpha = 1.0;
            } else {
              alpha = std::min(1.0, ANC_alpha0 * std::pow(1.0 + ANC_epsilon, r_ShiftAfter[PeriodIndex]));
              r_ShiftAfter[PeriodIndex]++;
            }
            int C = (N > 0) ? std::max(1, (int)std::ceil(N * alpha)) : 0;
            int evaluationsCount = 0;

            CandidateObjectiveValue = -std::numeric_limits<double>::infinity();

            std::vector<MineBlock *> blocks(
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].begin(),
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].end());

            // Shuffle solo en fase de refinamiento
            if (ancRefinementPhase) {
              static thread_local std::mt19937 rand_engine(std::random_device{}());
              std::shuffle(blocks.begin(), blocks.end(), rand_engine);
            }

            int targetC = std::min(C, (int)blocks.size());
            std::atomic<int> nextBlockIndex(0);
            int totalWorkers = NumberOfThreads + 1;
            std::vector<double> bestObjVec(
                totalWorkers, -std::numeric_limits<double>::infinity());
            std::vector<MineBlock *> bestBVec(totalWorkers, nullptr);

            auto workerFunc = [&](int t) {
              ProcessingOptimizer *opt =
                  (t < NumberOfThreads) ? ProcessingOptimizerThreadVector[t]
                                        : this->ProcessingOptimizerInstance;
              while (true) {
                int idx = nextBlockIndex.fetch_add(1);
                if (idx >= targetC)
                  break;

                MineBlock *b = blocks[idx];

                double obj = this->TestShiftAfter(
                    (*(*this->Data)
                          .GetOreBody())[b->XIndex][b->YIndex][b->ZIndex],
                    *opt);

                if (obj != -std::numeric_limits<double>::infinity() &&
                    obj >= bestObjVec[t]) {
                  bestObjVec[t] = obj;
                  bestBVec[t] = b;
                }
              }
            };

            std::vector<std::thread> workers;
            for (int t = 0; t < NumberOfThreads; t++) {
              workers.emplace_back(workerFunc, t);
            }
            workerFunc(NumberOfThreads); // Main thread work

            for (auto &w : workers) {
              w.join();
            }

            for (int t = 0; t < totalWorkers; t++) {
              if (bestObjVec[t] != -std::numeric_limits<double>::infinity() &&
                  bestObjVec[t] >= CandidateObjectiveValue) {
                CandidateObjectiveValue = bestObjVec[t];
                CandidateBlock = bestBVec[t];
              }
            }
            //std::cout << "CandidateObjectiveValue: " << std::to_string(CandidateObjectiveValue) << " NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
            // If candidate solution supercedes incumbent, then candidate
            // becomes the new incumbent
            if (CandidateObjectiveValue >= (*((*this->Data).GetNPV()))) {

              //std::cout << "CandidateObjectiveValue: " << std::to_string(CandidateObjectiveValue) << " NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
              if ((CandidateObjectiveValue - (*((*this->Data).GetNPV()))) >
                  (*((*this->Data).GetNPV())) * 0.000001) {
                SolutionHasImproved = true;
                SolutionHasImprovedInCurrentNeighbourhood = true;
                std::cout << "Valor Antes: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
                (*((*this->Data).GetNPV())) = CandidateObjectiveValue;
                std::cout << "Valor Despues: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
              }

              //std::cout << "Shif-After de: " << (*CandidateBlock).XIndex << " - " << (*CandidateBlock).YIndex << " - " << (*CandidateBlock).ZIndex << std::endl;
              //std::cout << "Shift-After -> Valor Antes NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
              this->ExecuteShiftAfter(*CandidateBlock,
                                      ProcessingOptimizerThreadVector);
              //std::cout << "Shift-After -> Valor Despues NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
              VisitNeighbourhood1 = true;
              VisitNeighbourhood3 = true;
              if (PeriodIndex > 0) {
                VisitPeriodInNeighbourhood1[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood2[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood3[PeriodIndex - 1] = true;
              }
              VisitPeriodInNeighbourhood1[PeriodIndex] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex] = true;
              VisitPeriodInNeighbourhood1[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex + 1] = true;

            } else {
              VisitPeriodInNeighbourhood2[PeriodIndex] = false;
            }
          } // Enf If (VisitPeriodIn Neighbourhood2[periodIndex])
          //std::cout << "Llega "  + std::to_string(PeriodIndex)<< std::endl;
        } // End For PeriodIndex

      } while (SolutionHasImprovedInCurrentNeighbourhood);
      time(&Termino);

      std::cerr << "\r                                                         "
                   "      \r"
                << std::flush;
      std::cout << "    OK - Time: " << difftime(Termino, Inicio) << " s."
                << std::endl;
      TotalTimeShiftAfter += difftime(Termino, Inicio);
      //std::cout << "    OK" << std::endl;
    } // End of the If (VisitNeighbourhood2)

    // Shift-Before
    if (VisitNeighbourhood3) {
      std::cout << "  ->Entering Shift-Before Neighbourhood....." << std::endl;
      VisitNeighbourhood3 = false;
      time(&Inicio);

      int shiftBeforePass = 0;
      do { // Begin of While (SolutionHasImprovedInCurrentNeighbourhood)
        shiftBeforePass++;
        SolutionHasImprovedInCurrentNeighbourhood = false;
        double TestObjectiveValue;
        //double TestObjectiveValueThread;
        MineBlock *PreCandidateBlock;
        //MineBlock* PreCandidateBlockThread;

        for (int PeriodIndex = 1;
             PeriodIndex <=
             stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]);
             PeriodIndex++) {
          std::cerr << "\r[Progreso] Shift-Before - Periodo: " << PeriodIndex
                    << "/" << numPeriods << " (Lim: " << DynamicLimit
                    << " / Fallos: " << PassesWithoutImprovement << ")   "
                    << std::flush;
          if (VisitPeriodInNeighbourhood3[PeriodIndex]) {
            std::cout << "Shift-Before -> Period: " +
                             std::to_string(PeriodIndex)
                      << std::endl;

            // ANC coverage calculation: N = blocks in this period; C >= 1 when
            // N > 0
            int N = (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].size();
            // A1: alpha por fases
            double alpha;
            if (!ancRefinementPhase) {
              alpha = 1.0;
            } else {
              alpha = std::min(1.0, ANC_alpha0 * std::pow(1.0 + ANC_epsilon, r_ShiftBefore[PeriodIndex]));
              r_ShiftBefore[PeriodIndex]++;
            }
            int C = (N > 0) ? std::max(1, (int)std::ceil(N * alpha)) : 0;
            int evaluationsCount = 0;

            CandidateObjectiveValue = -std::numeric_limits<double>::infinity();

            // Find candidate solution
            std::vector<MineBlock *> blocks(
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].begin(),
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].end());

            // Shuffle solo en fase de refinamiento
            if (ancRefinementPhase) {
              static thread_local std::mt19937 rand_engine(std::random_device{}());
              std::shuffle(blocks.begin(), blocks.end(), rand_engine);
            }

            int targetC = std::min(C, (int)blocks.size());
            std::atomic<int> nextBlockIndex(0);
            int totalWorkers = NumberOfThreads + 1;
            std::vector<double> bestObjVec(
                totalWorkers, -std::numeric_limits<double>::infinity());
            std::vector<MineBlock *> bestBVec(totalWorkers, nullptr);

            auto workerFunc = [&](int t) {
              ProcessingOptimizer *opt =
                  (t < NumberOfThreads) ? ProcessingOptimizerThreadVector[t]
                                        : this->ProcessingOptimizerInstance;
              while (true) {
                int idx = nextBlockIndex.fetch_add(1);
                if (idx >= targetC)
                  break;

                MineBlock *b = blocks[idx];

                double obj = this->TestShiftBefore(
                    (*(*this->Data)
                          .GetOreBody())[b->XIndex][b->YIndex][b->ZIndex],
                    *opt, DynamicLimit);

                if (obj != -std::numeric_limits<double>::infinity() &&
                    obj >= bestObjVec[t]) {
                  bestObjVec[t] = obj;
                  bestBVec[t] = b;
                }
              }
            };

            std::vector<std::thread> workers;
            for (int t = 0; t < NumberOfThreads; t++) {
              workers.emplace_back(workerFunc, t);
            }
            workerFunc(NumberOfThreads); // Main thread work

            for (auto &w : workers) {
              w.join();
            }

            for (int t = 0; t < totalWorkers; t++) {
              if (bestObjVec[t] != -std::numeric_limits<double>::infinity() &&
                  bestObjVec[t] >= CandidateObjectiveValue) {
                CandidateObjectiveValue = bestObjVec[t];
                CandidateBlock = bestBVec[t];
              }
            }
            //std::cout << "CandidateObjectiveValue: " << std::to_string(CandidateObjectiveValue) << " NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
            // If candidate solution supercedes incumbent, then candidate
            // becomes the new incumbent
            if (CandidateObjectiveValue >= (*(*this->Data).GetNPV())) {

              //std::cout << "CandidateObjectiveValue: " << std::to_string(CandidateObjectiveValue) << " NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
              if ((CandidateObjectiveValue - (*(*this->Data).GetNPV())) >
                  (*(*this->Data).GetNPV()) * 0.000001) {
                SolutionHasImproved = true;
                SolutionHasImprovedInCurrentNeighbourhood = true;
                std::cout << "Valor Antes: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
                std::cout << "Valor Despues: " +
                                 std::to_string(CandidateObjectiveValue)
                          << std::endl;
                (*(*this->Data).GetNPV()) = CandidateObjectiveValue;
              }
              //std::cout << "Shift-Before -> Valor Antes NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;

              //std::cout << "Shif-Before de: " << (*CandidateBlock).XIndex << " - " << (*CandidateBlock).YIndex << " - " << (*CandidateBlock).ZIndex << std::endl;
              this->ExecuteShiftBefore(*CandidateBlock,
                                       ProcessingOptimizerThreadVector);
              //std::cout << "Shift-Before -> Valor Despues NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
              VisitNeighbourhood1 = true;
              VisitNeighbourhood2 = true;
              VisitPeriodInNeighbourhood1[PeriodIndex - 1] =
                  true; // may need override "false" from previous pass
              VisitPeriodInNeighbourhood2[PeriodIndex - 1] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex - 1] = true;
              VisitPeriodInNeighbourhood1[PeriodIndex] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex] = true;

              if (PeriodIndex <
                  stoi(
                      (*(*this->Data).GetConfiguration())["NumberOfPeriods"])) {
                VisitPeriodInNeighbourhood1[PeriodIndex + 1] = true;
                VisitPeriodInNeighbourhood2[PeriodIndex + 1] = true;
                VisitPeriodInNeighbourhood3[PeriodIndex + 1] = true;
              }
            } else {
              VisitPeriodInNeighbourhood3[PeriodIndex] = false;
            }
          }
        } // End For PeriodIndex
      } while (SolutionHasImprovedInCurrentNeighbourhood);

      time(&Termino);

      std::cerr << "\r                                                         "
                   "      \r"
                << std::flush;
      std::cout << "    OK - Time: " << difftime(Termino, Inicio) << " s."
                << std::endl;
      TotalTimeShiftBefore += difftime(Termino, Inicio);
      //std::cout << "    Ok" << std::endl;

    } // End of the If (VisitNeighbourhood3)

    /*std::cout << "Despues de Shift Before" << std::endl;
    std::cout << "SolutionHasImproved: " << SolutionHasImproved << std::endl;
    std::cout << "PassesWithoutImprovement: " << PassesWithoutImprovement <<
    std::endl; std::cout << "Visitar Exchange: " << VisitNeighbourhood1 <<
    std::endl; std::cout << "Visitar Shift-After: " << VisitNeighbourhood2 <<
    std::endl; std::cout << "Visitar Shift-Before: " << VisitNeighbourhood3 <<
    std::endl;*/

    // === Detección de transición de fase ANC ===
    if (!ancRefinementPhase && npvAtCycleStart > 0.0) {
      double currentNPV = (*(*this->Data).GetNPV());
      double improvement = (currentNPV - npvAtCycleStart) / npvAtCycleStart;
      if (improvement < ANC_PHASE_THRESHOLD) {
        ancRefinementPhase = true;
        std::cout << "\n[ANC] === TRANSICION A FASE DE REFINAMIENTO ==="
                  << std::endl;
        std::cout << "[ANC] NPV inicio ciclo: " << npvAtCycleStart
                  << " -> NPV fin ciclo: " << currentNPV
                  << " (mejora: " << (improvement * 100.0) << "%)" << std::endl;
        std::cout << "[ANC] ANC activado con alpha0=" << ANC_alpha0
                  << " epsilon=" << ANC_epsilon << std::endl;
      }
    }

    // A1: reset simple
    if (SolutionHasImproved) {
      PassesWithoutImprovement = 0;
      DynamicLimit = MaxValidationLimit;
      // Reset contadores ANC para la fase de refinamiento
      std::fill(r_Exchange.begin(), r_Exchange.end(), 0);
      std::fill(r_ShiftAfter.begin(), r_ShiftAfter.end(), 0);
      std::fill(r_ShiftBefore.begin(), r_ShiftBefore.end(), 0);
    } else {
      PassesWithoutImprovement++;
      DynamicLimit = MaxValidationLimit * (PassesWithoutImprovement + 1);
    }


  } while (PassesWithoutImprovement < MaximumPassesWithoutImprovement);

  //std::cout << "  Optimized NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;

  auto GlobalEnd = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> GlobalDiff = GlobalEnd - GlobalStart;

  std::cout << "\n============================================\n";
  std::cout << "Tiempo Total Optimization: " << GlobalDiff.count() << " s\n";
  std::cout << std::fixed << std::setprecision(2)
            << "NPV Final: " << (*(*this->Data).GetNPV()) << "\n";
  std::cout << "1. Exchange (N1):     " << TotalTimeExchange << " s\n";
  std::cout << "2. Shift-After (N2):  " << TotalTimeShiftAfter << " s\n";
  std::cout << "3. Shift-Before (N3): " << TotalTimeShiftBefore << " s\n";
  std::cout << "============================================\n";
  std::cout << "\n--- INSTRUMENTACION SHIFT-BEFORE ---\n";
  std::cout << "Total llamadas a TestShiftBefore:    " << sbTotalCalls << "\n";
  std::cout << "Veces que el limite se activo:        " << sbLimitHits << "\n";
  std::cout << "Veces cortado por tonelaje:           " << sbTonnageExits
            << "\n";
  std::cout << "Veces que llego a ProcessingOpt.Test:  " << sbTestCalls << "\n";
  std::cout << "Cadena mas larga (comparaciones):     " << sbMaxChain << "\n";
  std::cout << "Cadena promedio: "
            << (sbTotalCalls > 0 ? (double)sbTotalComparisons / sbTotalCalls
                                 : 0)
            << "\n";
  std::cout << "====================================\n\n";
}

void Optimization::MakePostponableMineBlockList(
    int periodIndex, std::forward_list<MineBlock *> &postponableMineBlockList) {
  // Clear existing content of list
  postponableMineBlockList.clear();

  for (MineBlockSet::iterator mineBlockIterator =
           (*(*this->Data).GetBlocksInPeriod())[periodIndex].begin();
       mineBlockIterator !=
       (*(*this->Data).GetBlocksInPeriod())[periodIndex].end();
       ++mineBlockIterator) {
    if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] <
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*mineBlockIterator]) {
      postponableMineBlockList.push_front(*mineBlockIterator);
    }
  }
}

void Optimization::MakeExpeditableMineBlockList(
    int periodIndex, std::forward_list<MineBlock *> &expeditableMineBlockList) {
  expeditableMineBlockList.clear();

  for (MineBlockSet::iterator mineBlockIterator =
           (*(*this->Data).GetBlocksInPeriod())[periodIndex].begin();
       mineBlockIterator !=
       (*(*this->Data).GetBlocksInPeriod())[periodIndex].end();
       ++mineBlockIterator) {
    //if ((*mineBlockIterator)->XIndex == 1 and (*mineBlockIterator)->YIndex == 16 and (*mineBlockIterator)->ZIndex == 1){
    //  std::cout << "ERROR.................... ERROR" << std::endl;
    //}
    if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] >
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*mineBlockIterator]) {
      expeditableMineBlockList.push_front(*mineBlockIterator);
    }
  }
}

double
Optimization::TestShiftBefore(MineBlock &b,
                              ProcessingOptimizer &processingOptimizerInstance,
                              int validationLimit) {
  sbTotalCalls++;

  MineBlockSet TransferredBlocks;
  std::forward_list<MineBlock *> ActiveBlocks, UnexploredBlocks;
  int CurrentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
  int TargetPeriod = CurrentPeriod - 1;
  double RemainingMineTonnageCapacity =
      (*(*this->Data).GetMaximumMiningTonnageOfPeriod())[TargetPeriod] -
      (*(*this->Data).GetMiningTonnageOfPeriod())[TargetPeriod];
  double TransferredMiningTonnage = 0;
  ActiveBlocks.push_front(&b);
  TransferredBlocks.insert(&b);

  int currentComparisons = 0;

  do {
    for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
             ActiveBlocks.begin();
         MineBlockIteratorList != ActiveBlocks.end(); ++MineBlockIteratorList) {
      TransferredMiningTonnage +=
          (*this->Data).GetRockTonnageOfMineBlock(*MineBlockIteratorList);
    }

    if (TransferredMiningTonnage > RemainingMineTonnageCapacity) {
      sbTonnageExits++;
      sbTotalComparisons += currentComparisons;
      if (currentComparisons > sbMaxChain)
        sbMaxChain = currentComparisons;
      return (-std::numeric_limits<double>::infinity());
    }

    do {
      currentComparisons++;
      if (currentComparisons > validationLimit) {
        sbLimitHits++;
        sbTotalComparisons += currentComparisons;
        if (currentComparisons > sbMaxChain)
          sbMaxChain = currentComparisons;
        return (-std::numeric_limits<double>::infinity());
      }
      // The following FOR counts the number of predecessors that the block has.
      // In case this number is below 9 means one or more boundaries have been
      // reached; therefore, the solution is not feasible.
      double NumberOfPredecessors = 0;

      for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
               ActiveBlocks.front()->ImmediatePredecessorBlocks.begin();
           MineBlockIteratorList !=
           ActiveBlocks.front()->ImmediatePredecessorBlocks.end();
           ++MineBlockIteratorList) {
        // Se pregunta si el bloque pertenece al UPL. Basta con que uno sólo no
        // sea parte del ULP para que se deseche la opción.
        std::unordered_set<int>::const_iterator got =
            (*(*this->Data).GetConsecutivePositions())
                .find((*MineBlockIteratorList)->ConsecutivePosition);
        if ((got == (*(*this->Data).GetConsecutivePositions()).end()) or
            (stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) !=
                 CurrentPeriod and
             (*(*this->Data)
                   .GetExtractionPeriodOfBlock())[*MineBlockIteratorList] ==
                 stoi(
                     (*(*this->Data).GetConfiguration())["NumberOfPeriods"]))) {
          //if (stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) != CurrentPeriod and (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] == stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"])){
          return (-std::numeric_limits<double>::infinity());
        }
        NumberOfPredecessors++;
      }
      // If NumberOfPredecessors == 0 means that the block is in Z = 1.
      //  Only one block is needed to invalidate the entire attempt.
      if (NumberOfPredecessors != 0 and NumberOfPredecessors < 9) {
        return (-std::numeric_limits<double>::infinity());
      }

      // This FOR takes the first mineblock of the forward_list ActiveBlocks,
      // and identifies the predecessors
      for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
               ActiveBlocks.front()->ImmediatePredecessorBlocks.begin();
           MineBlockIteratorList !=
           ActiveBlocks.front()->ImmediatePredecessorBlocks.end();
           ++MineBlockIteratorList) {
        // This IF makes sure that the mineblocks to be considered must be from
        // the period Current (that is part of the VND)
        // Besides, It avoids that a mineblock can be considered more than once
        if (((*(*this->Data)
                   .GetExtractionPeriodOfBlock())[*MineBlockIteratorList] ==
             CurrentPeriod) and
            (TransferredBlocks.find(*MineBlockIteratorList) ==
             TransferredBlocks.end())) {

          // The predecessor blocks of the mineblock, are added to the list
          // UnexploredBlocks
          UnexploredBlocks.push_front(*MineBlockIteratorList);
          // The predecessor blocks are now considered as transferred
          TransferredBlocks.insert(*MineBlockIteratorList);
        }
      }

      // It is deleted the first mineblock of the forward_list ActiveBlocks
      ActiveBlocks.pop_front();
    } while (!ActiveBlocks.empty());

    // The mineblocks storages in UnexploredBlocks are moved to ActiveBlocks to
    // be analyzed in a future loop of the Do-While
    ActiveBlocks.swap(UnexploredBlocks);

  } while (!ActiveBlocks.empty());

  // Processing stream
  sbTestCalls++;
  sbTotalComparisons += currentComparisons;
  if (currentComparisons > sbMaxChain)
    sbMaxChain = currentComparisons;
  MineBlockSet Empty;
  return (processingOptimizerInstance.Test(CurrentPeriod, TransferredBlocks,
                                           TargetPeriod, Empty));
}

void Optimization::ExecuteShiftBefore(
    MineBlock &b,
    std::vector<ProcessingOptimizer *> &processingOptimizerInstanceVector) {
  int CurrentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
  int TargetPeriod = CurrentPeriod - 1;
  std::forward_list<MineBlock *> ActiveBlocks, UnexploredBlocks;
  MineBlockSet TransferredBlocks;

  ActiveBlocks.push_front(&b);
  TransferredBlocks.insert(&b);
  // The Initial change is carried out
  //std::cout << "Change carried out!" << std::endl;
  (*(*this->Data).GetBlocksInPeriod())[CurrentPeriod].erase(&b);
  (*(*this->Data).GetBlocksInPeriod())[TargetPeriod].insert(&b);
  (*(*this->Data).GetExtractionPeriodOfBlock())[&b] = TargetPeriod;

  do {
    do {
      for (std::forward_list<MineBlock *>::iterator MineBlockListIterator =
               ActiveBlocks.front()->ImmediatePredecessorBlocks.begin();
           MineBlockListIterator !=
           ActiveBlocks.front()->ImmediatePredecessorBlocks.end();
           ++MineBlockListIterator) {
        if ((*(*this->Data)
                  .GetExtractionPeriodOfBlock())[*MineBlockListIterator] ==
            CurrentPeriod) {
          UnexploredBlocks.push_front(*MineBlockListIterator);
          TransferredBlocks.insert(*MineBlockListIterator);
          (*(*this->Data).GetBlocksInPeriod())[CurrentPeriod].erase(
              *MineBlockListIterator);
          (*(*this->Data).GetBlocksInPeriod())[TargetPeriod].insert(
              *MineBlockListIterator);
          (*(*this->Data)
                .GetExtractionPeriodOfBlock())[*MineBlockListIterator] =
              TargetPeriod;
        }
      }
      ActiveBlocks.pop_front();

    } while (!ActiveBlocks.empty());

    ActiveBlocks.swap(UnexploredBlocks);

  } while (!ActiveBlocks.empty());

  for (MineBlockSet::iterator BlockSetIterator = TransferredBlocks.begin();
       BlockSetIterator != TransferredBlocks.end(); ++BlockSetIterator) {
    for (std::forward_list<MineBlock *>::iterator MineBlockListIterator =
             (*BlockSetIterator)->ImmediateSuccessorBlocks.begin();
         MineBlockListIterator !=
         (*BlockSetIterator)->ImmediateSuccessorBlocks.end();
         ++MineBlockListIterator) {
      if (CurrentPeriod ==
          (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
              [*MineBlockListIterator]) {
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*MineBlockListIterator] = 0;
        for (std::forward_list<MineBlock *>::iterator MineBlockListIterator2 =
                 (*MineBlockListIterator)->ImmediatePredecessorBlocks.begin();
             MineBlockListIterator2 !=
             (*MineBlockListIterator)->ImmediatePredecessorBlocks.end();
             ++MineBlockListIterator2) {
          if ((*(*this->Data)
                    .GetExtractionPeriodOfBlock())[*MineBlockListIterator2] >
              (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
                  [*MineBlockListIterator]) {
            (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
                [*MineBlockListIterator] =
                    (*(*this->Data).GetExtractionPeriodOfBlock())
                        [*MineBlockListIterator2];
          }
        }
      }
    }
  }

  for (MineBlockSet::iterator BlockSetIterator = TransferredBlocks.begin();
       BlockSetIterator != TransferredBlocks.end(); ++BlockSetIterator) {
    for (std::forward_list<MineBlock *>::iterator MineBlockListIterator =
             (*BlockSetIterator)->ImmediatePredecessorBlocks.begin();
         MineBlockListIterator !=
         (*BlockSetIterator)->ImmediatePredecessorBlocks.end();
         ++MineBlockListIterator) {
      if (TargetPeriod <
          (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
              [*MineBlockListIterator]) {
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*MineBlockListIterator] = TargetPeriod;
      }
    }
  }

  for (MineBlockSet::iterator BlockSetIterator = TransferredBlocks.begin();
       BlockSetIterator != TransferredBlocks.end(); ++BlockSetIterator) {
    (*(*this->Data).GetMiningTonnageOfPeriod())[CurrentPeriod] -=
        (*this->Data).GetRockTonnageOfMineBlock(*BlockSetIterator);
    (*(*this->Data).GetMiningTonnageOfPeriod())[TargetPeriod] +=
        (*this->Data).GetRockTonnageOfMineBlock(*BlockSetIterator);
    (*(*this->Data).GetExpectedMiningCost()) +=
        (*BlockSetIterator)->ExpectedCostOfMiningBlockInPeriod[TargetPeriod] -
        (*BlockSetIterator)->ExpectedCostOfMiningBlockInPeriod[CurrentPeriod];
    //(*(*this->Data).GetExpectedMiningPrice()) += (*BlockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[TargetPeriod] - (*BlockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[CurrentPeriod];
  }
  //std::cout << "Termina el Execute Shift-Before" << std::endl;
  //Update processing optimization data
  MineBlockSet Empty;
  (*this->ProcessingOptimizerInstance).Execute(CurrentPeriod, TransferredBlocks, TargetPeriod, Empty);

  /*for (std::vector<ProcessingOptimizer*>::iterator processingOptimizerIterator = processingOptimizerInstanceVector.begin(); processingOptimizerIterator != processingOptimizerInstanceVector.end(); processingOptimizerIterator++)
    (*processingOptimizerIterator)->Execute(CurrentPeriod, TransferredBlocks, TargetPeriod, Empty);*/
  //processingOptimizerInstance.Execute(CurrentPeriod, TransferredBlocks, TargetPeriod, Empty);
}

double Optimization::TestExchange(MineBlock& b, MineBlock& bp, ProcessingOptimizer& processingOptimizerInstance){
	int initialPeriodOfB = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
	int initialPeriodOfBPrime = (*(*this->Data).GetExtractionPeriodOfBlock())[&bp];
		
	//Verify that mine tonnage constraint is satisfied. Otherwise, return (-infinity)
	if ((*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfB] + (*this->Data).GetRockTonnageOfMineBlock(&bp) - (*this->Data).GetRockTonnageOfMineBlock(&b) > (*(*this->Data).GetMaximumMiningTonnageOfPeriod())[initialPeriodOfB] or (*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfBPrime] + (*this->Data).GetRockTonnageOfMineBlock(&b) - (*this->Data).GetRockTonnageOfMineBlock(&bp) > (*(*this->Data).GetMaximumMiningTonnageOfPeriod())[initialPeriodOfBPrime]){
		return (-std::numeric_limits<double>::infinity());
	}

	double NumberOfPredecessors = 0;

	for (std::forward_list<MineBlock*>::iterator MineBlockIteratorList = b.ImmediatePredecessorBlocks.begin(); MineBlockIteratorList != b.ImmediatePredecessorBlocks.end(); ++MineBlockIteratorList){
		// Se pregunta si el bloque pertenece al UPL. Basta con que uno sólo no sea parte del ULP para que se deseche la opción.
		std::unordered_set <int>::const_iterator got = (*(*this->Data).GetConsecutivePositions()).find((*MineBlockIteratorList)->ConsecutivePosition);

		if (got == (*(*this->Data).GetConsecutivePositions()).end() or (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] == stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) or (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] > initialPeriodOfB){
		//if ((*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] == stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) or (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] > initialPeriodOfB){
			return (-std::numeric_limits<double>::infinity());
		}
		NumberOfPredecessors++;
	}
	// If NumberOfPredecessors == 0 means that the block is at the surface (Z == MaxZ),
	// so it has no blocks above to be extracted first. In that case the loop body
	// is skipped entirely and the count stays at 0, which is a valid scenario.
	// Only one block is needed to invalidate the entire attempt.
	if (NumberOfPredecessors != 0 and NumberOfPredecessors < 9){
		//std::cout << "Se corta dentro de la cantidad de Number of Predecessors: " + std::to_string(NumberOfPredecessors) << std::endl;
		return (-std::numeric_limits<double>::infinity());
	}

	NumberOfPredecessors = 0;

	for (std::forward_list<MineBlock*>::iterator MineBlockIteratorList = bp.ImmediatePredecessorBlocks.begin(); MineBlockIteratorList != bp.ImmediatePredecessorBlocks.end(); ++MineBlockIteratorList){
		// Se pregunta si el bloque pertenece al UPL. Basta con que uno sólo no sea parte del ULP para que se deseche la opción.
		std::unordered_set <int>::const_iterator got = (*(*this->Data).GetConsecutivePositions()).find((*MineBlockIteratorList)->ConsecutivePosition);

		if (got == (*(*this->Data).GetConsecutivePositions()).end() or (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] == stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) or (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] > initialPeriodOfBPrime){
		//if ((*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] == stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) or (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] > initialPeriodOfBPrime){
			return (-std::numeric_limits<double>::infinity());
		}
		NumberOfPredecessors++;
	}
	// Only one block is needed to invalidate the entire attempt.
	if (NumberOfPredecessors != 0 and NumberOfPredecessors < 9){
		return (-std::numeric_limits<double>::infinity());
	}
	
	//Verify that predecessor excavation contraints are satisfied. Otherwise, return (-infinity)
	if (initialPeriodOfB < initialPeriodOfBPrime){
		//Block b cannot be exchanged forward with bp if bp is a successor of b
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediateSuccessorBlocks.begin(); mineBlockIterator != b.ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
			if (*mineBlockIterator == &bp)
				return (-std::numeric_limits<double>::infinity());
		
		//Block b cannot be postponed beyond the its (immediate) successors
		//Note: this comparison is not necessary if b has been predetermined to be postponable (see MakePostponableMineBlockList method)
		if (initialPeriodOfBPrime > (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[&b])
			return (-std::numeric_limits<double>::infinity());

		//Block bp cannot be expedited ahead of its (immediate) predecessors
		//Note: this comparison is not necessary if bp has been predetermined to be expeditable (see MakeExpeditableMineBlockList method)
		if (initialPeriodOfB < (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[&bp])
			return (-std::numeric_limits<double>::infinity());
	}
	else{
		//Block b cannot be exchanged backward with bp if bp is a predecessor of b
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediatePredecessorBlocks.begin(); mineBlockIterator != b.ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (*mineBlockIterator == &bp)
				return (-std::numeric_limits<double>::infinity());

		//Block b cannot be expedited ahead of its (immediate) predecessors
		//Note: this comparison is not necessary if b has been predetermined to be expeditable (see MakeExpeditableMineBlockList method)
		if (initialPeriodOfBPrime < (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[&b])
			return (-std::numeric_limits<double>::infinity());

		//Block bp cannot be postponed beyond the its (immediate) successors
		//Note: this comparison is not necessary if bp has been predetermined to be expeditable (see MakeExpeditableMineBlockList method)
		if (initialPeriodOfB > (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[&bp])
			return (-std::numeric_limits<double>::infinity());
	}

	MineBlockSet TransferredBlockB;
	MineBlockSet TransferredBlockBP;
	TransferredBlockB.insert(&b);
	TransferredBlockBP.insert(&bp);
	
	return (processingOptimizerInstance.Test(initialPeriodOfB, TransferredBlockB, initialPeriodOfBPrime, TransferredBlockBP));
}

void Optimization::ExecuteExchange(MineBlock& b, MineBlock& bp, std::vector<ProcessingOptimizer*>& processingOptimizerInstanceVector){
	int initialPeriodOfB = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
	int initialPeriodOfBPrime = (*(*this->Data).GetExtractionPeriodOfBlock())[&bp];
	
	//Update BlocksInPeriod
	(*(*this->Data).GetBlocksInPeriod())[initialPeriodOfB].erase(&b);
	(*(*this->Data).GetBlocksInPeriod())[initialPeriodOfBPrime].insert(&b);
	(*(*this->Data).GetBlocksInPeriod())[initialPeriodOfB].insert(&bp);
	(*(*this->Data).GetBlocksInPeriod())[initialPeriodOfBPrime].erase(&bp);

	//Update ExtractionPeriodOfBlock
	(*(*this->Data).GetExtractionPeriodOfBlock())[&b] = initialPeriodOfBPrime;
	(*(*this->Data).GetExtractionPeriodOfBlock())[&bp] = initialPeriodOfB;
	
	//Update LastestImmediatePredecessorPeriodOfBlock for immediate successors of b
	if (initialPeriodOfBPrime > initialPeriodOfB) //if b has been postposed then it may become a new determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediateSuccessorBlocks.begin(); mineBlockIterator != b.ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfBPrime > (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator])
				(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = initialPeriodOfBPrime;
	else if (initialPeriodOfBPrime < initialPeriodOfB) //if b has been expedited then there may be cases where it had been, and is no longer, a determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediateSuccessorBlocks.begin(); mineBlockIterator != b.ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfB == (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator]){ //check if it had been a determinant
				(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = 0;
				for (std::forward_list<MineBlock*>::iterator mineBlockIterator2 = (*mineBlockIterator)->ImmediatePredecessorBlocks.begin(); mineBlockIterator2 != (*mineBlockIterator)->ImmediatePredecessorBlocks.end(); ++mineBlockIterator2)
					if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2] > (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator])
						(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2];
			}

	//Update LastestImmediatePredecessorPeriodOfBlock for immediate successors of bp
	if (initialPeriodOfB > initialPeriodOfBPrime) //if bp has been postposed then it may become a new determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = bp.ImmediateSuccessorBlocks.begin(); mineBlockIterator != bp.ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfB > (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator])
				(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = initialPeriodOfB;
	else if (initialPeriodOfB < initialPeriodOfBPrime) //if bp has been expedited then there may be cases where it had been, and is no longer, a determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = bp.ImmediateSuccessorBlocks.begin(); mineBlockIterator != bp.ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfBPrime == (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator]){ //check if it had been a determinant
				(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = 0;
				for (std::forward_list<MineBlock*>::iterator mineBlockIterator2 = (*mineBlockIterator)->ImmediatePredecessorBlocks.begin(); mineBlockIterator2 != (*mineBlockIterator)->ImmediatePredecessorBlocks.end(); ++mineBlockIterator2)
					if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2] > (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator])
						(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2];
			}

	//Update EarliestImmediateSuccessorPeriodOfBlock for immediate predecessors of b
	if (initialPeriodOfBPrime < initialPeriodOfB) // if b has been expedited then it may become a new determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediatePredecessorBlocks.begin(); mineBlockIterator != b.ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfBPrime < (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator])
				(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = initialPeriodOfBPrime;
	else if (initialPeriodOfBPrime > initialPeriodOfB) // if b has been postponed then there may be cases where it had been, and is no longer, a determinant of EarliestImmediateSuccessorPeriodOfBlock
	{
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediatePredecessorBlocks.begin(); mineBlockIterator != b.ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfB == (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator]) // check if it had been a determinant
			{
				//(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) - 1;

				(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]);
				for (std::forward_list<MineBlock*>::iterator mineBlockIterator2 = (*mineBlockIterator)->ImmediateSuccessorBlocks.begin(); mineBlockIterator2 != (*mineBlockIterator)->ImmediateSuccessorBlocks.end(); ++mineBlockIterator2)
					if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2] < (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator])
						(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2];
			}
	}

	//Update EarliestImmediateSuccessorPeriodOfBlock for immediate predecessors of bp
	if (initialPeriodOfB > initialPeriodOfBPrime) // if bp has been postposed then there may be cases where it had been, and is no longer, a determinant of EarliestImmediateSuccessorPeriodOfBlock
	{
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = bp.ImmediatePredecessorBlocks.begin(); mineBlockIterator != bp.ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfBPrime == (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator]) // check if it had been a determinant
			{
				//(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) - 1;

				(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]);
				for (std::forward_list<MineBlock*>::iterator mineBlockIterator2 = (*mineBlockIterator)->ImmediateSuccessorBlocks.begin(); mineBlockIterator2 != (*mineBlockIterator)->ImmediateSuccessorBlocks.end(); ++mineBlockIterator2)
					if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2] < (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator])
						(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2];
			}
	}
	else if (initialPeriodOfB < initialPeriodOfBPrime) // if bp has expedited then it may become a new determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = bp.ImmediatePredecessorBlocks.begin(); mineBlockIterator != bp.ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfB < (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator])
				(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = initialPeriodOfB;
				
	//Update MiningTonnageOfPeriod
	(*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfB] += (*this->Data).GetRockTonnageOfMineBlock(&bp) - (*this->Data).GetRockTonnageOfMineBlock(&b);
	(*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfBPrime] += (*this->Data).GetRockTonnageOfMineBlock(&b)- (*this->Data).GetRockTonnageOfMineBlock(&bp);

	//Update ExpectedMiningCost
	(*(*this->Data).GetExpectedMiningCost()) += b.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfBPrime]
				 - b.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfB]
				 + bp.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfB]
				 - bp.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfBPrime];

	//Update ExpectedPriceCost
	//(*(*this->Data).GetExpectedMiningPrice())  += b.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfBPrime]
	//				 - b.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfB]
	//				 + bp.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfB]
	//				 - bp.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfBPrime];

	//Update processing optimization data
	MineBlockSet TransferredBlockB;
	MineBlockSet TransferredBlockBP;
	TransferredBlockB.insert(&b);
	TransferredBlockBP.insert(&bp);
	(*this->ProcessingOptimizerInstance).Execute(initialPeriodOfB, TransferredBlockB, initialPeriodOfBPrime, TransferredBlockBP);
	/*for (std::vector<ProcessingOptimizer*>::iterator processingOptimizerIterator = processingOptimizerInstanceVector.begin(); processingOptimizerIterator != processingOptimizerInstanceVector.end(); processingOptimizerIterator++)
		(*processingOptimizerIterator)->Execute(initialPeriodOfB, TransferredBlockB, initialPeriodOfBPrime, TransferredBlockBP);*/
	//processingOptimizerInstance.Execute(initialPeriodOfB, TransferredBlockB, initialPeriodOfBPrime, TransferredBlockBP);
}

double Optimization::TestShiftAfter(MineBlock& b, ProcessingOptimizer& processingOptimizerInstance){
	int currentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
	int targetPeriod = currentPeriod + 1;
	//std::cout << std::to_string(currentPeriod) + " - " + std::to_string(targetPeriod) << std::endl;
	std::forward_list<MineBlock*>::iterator mineBlockIterator;
	std::forward_list<MineBlock*> activeBlocks, unexploredBlocks;
	MineBlockSet transferredBlocks;

	//Verify that mine tonnage constraint is satisfied, using breadth-first-search.  Otherwise, return (-infinity)
	double remainingMineTonnageCapacity = (*(*this->Data).GetMaximumMiningTonnageOfPeriod())[targetPeriod] - (*(*this->Data).GetMiningTonnageOfPeriod())[targetPeriod];
	double transferredMiningTonnage = 0.0;
	activeBlocks.push_front(&b);
	transferredBlocks.insert(&b);
	do{
		//Tally tonnage across breadth
		for (mineBlockIterator = activeBlocks.begin(); mineBlockIterator != activeBlocks.end(); ++mineBlockIterator){
			transferredMiningTonnage += (*this->Data).GetRockTonnageOfMineBlock(*mineBlockIterator);
		}

		//Check if mine tonnage capacity is violated
		if (transferredMiningTonnage > remainingMineTonnageCapacity)
			return (-std::numeric_limits<double>::infinity());

		//Discover next layer of unexplored blocks,
		do{
			for (mineBlockIterator = activeBlocks.front()->ImmediateSuccessorBlocks.begin(); mineBlockIterator != activeBlocks.front()->ImmediateSuccessorBlocks.end(); ++mineBlockIterator){
				// Se pregunta si el bloque pertenece al UPL. Sólo se consideran bloques que pertenecen al UPL.
				std::unordered_set <int>::const_iterator got = (*(*this->Data).GetConsecutivePositions()).find((*mineBlockIterator)->ConsecutivePosition);

				if ((got != (*(*this->Data).GetConsecutivePositions()).end()) and ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] == currentPeriod) and (transferredBlocks.find(*mineBlockIterator) == transferredBlocks.end()))
				//if (((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] == currentPeriod) and
				//(transferredBlocks.find(*mineBlockIterator) == transferredBlocks.end())) //make sure that the block does not get visited twice
				{
					unexploredBlocks.push_front(*mineBlockIterator);
					transferredBlocks.insert(*mineBlockIterator);
				}
			}
			activeBlocks.pop_front();
		}
		while (!activeBlocks.empty());

		//Advance to the the next layer of blocks
		activeBlocks.swap(unexploredBlocks);
	}
	while(!activeBlocks.empty());

	MineBlockSet Empty;
	return (processingOptimizerInstance.Test(currentPeriod, transferredBlocks, targetPeriod, Empty));
}

void Optimization::ExecuteShiftAfter(MineBlock& b, std::vector<ProcessingOptimizer*>& processingOptimizerInstanceVector){
	int currentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
	int targetPeriod = currentPeriod + 1;
	std::forward_list<MineBlock*>::iterator mineBlockIterator, mineBlockIterator2;
	std::forward_list<MineBlock*> activeBlocks, unexploredBlocks;
	MineBlockSet transferredBlocks;
	MineBlockSet::iterator blockSetIterator;
	//GradeToRockAndMetalTonnageMapList transferredScenarioRockAndMetalTonnages;
	
	// Construct set of blocks to be transferred using breadth-wise traversal while updating BlocksInPeriod and ExtractionPeriodOfBlock
	activeBlocks.push_front(&b);
	transferredBlocks.insert(&b);
	(*(*this->Data).GetBlocksInPeriod())[currentPeriod].erase(&b);
	(*(*this->Data).GetBlocksInPeriod())[targetPeriod].insert(&b);
	(*(*this->Data).GetExtractionPeriodOfBlock())[&b] = targetPeriod;
	do{
		//Discover next layer of unexplored blocks 
		do{
			for (mineBlockIterator = activeBlocks.front()->ImmediateSuccessorBlocks.begin(); mineBlockIterator != activeBlocks.front()->ImmediateSuccessorBlocks.end(); ++mineBlockIterator){
				// Se pregunta si el bloque pertenece al UPL. Sólo se consideran bloques que pertenecen al UPL.
				std::unordered_set <int>::const_iterator got = (*(*this->Data).GetConsecutivePositions()).find((*mineBlockIterator)->ConsecutivePosition);

				if (got != (*(*this->Data).GetConsecutivePositions()).end() and (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] == currentPeriod){
				//if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] == currentPeriod){
					unexploredBlocks.push_front(*mineBlockIterator);
					transferredBlocks.insert(*mineBlockIterator);
					(*(*this->Data).GetBlocksInPeriod())[currentPeriod].erase(*mineBlockIterator);
					(*(*this->Data).GetBlocksInPeriod())[targetPeriod].insert(*mineBlockIterator);
					(*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] = targetPeriod;
				}
			}
			activeBlocks.pop_front();
		}
		while (!activeBlocks.empty());

		//Advance to the the next layer of blocks
		activeBlocks.swap(unexploredBlocks);
	}
	while(!activeBlocks.empty());
	
	//Update LastestImmediatePredecessorPeriodOfBlock for immediate successors of the transfered blocks
	for (blockSetIterator = transferredBlocks.begin(); blockSetIterator != transferredBlocks.end(); ++blockSetIterator)
		//The transfered blocks are being postponed, hence may become new determinants for LastestImmediatePredecessorPeriodOfBlock
		for (mineBlockIterator = (*blockSetIterator)->ImmediateSuccessorBlocks.begin(); mineBlockIterator != (*blockSetIterator)->ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
			if (targetPeriod > (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator])
				(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = targetPeriod;
	
	//Update EarliestImmediateSuccessorPeriodOfBlock for immediate predecessors of the transfered blocks
	for (blockSetIterator = transferredBlocks.begin(); blockSetIterator != transferredBlocks.end(); ++blockSetIterator)
		//The transfered blocks are being postponed. There are hence cases where these blocks had been, and are no longer, determinantes of EarliestImmediateSuccessorPeriodOfBlock
		for (mineBlockIterator = (*blockSetIterator)->ImmediatePredecessorBlocks.begin(); mineBlockIterator != (*blockSetIterator)->ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (currentPeriod == (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator]){ //check if it had been a determinant
				//(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]) - 1;

				(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = stoi((*(*this->Data).GetConfiguration())["NumberOfPeriods"]);
				for (mineBlockIterator2 = (*mineBlockIterator)->ImmediateSuccessorBlocks.begin(); mineBlockIterator2 != (*mineBlockIterator)->ImmediateSuccessorBlocks.end(); ++mineBlockIterator2)
					if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2] < (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator])
						(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2];
			}
	
	//Excecute transfer in mining tonnage
	for (blockSetIterator = transferredBlocks.begin(); blockSetIterator != transferredBlocks.end(); ++blockSetIterator){
		(*(*this->Data).GetMiningTonnageOfPeriod())[currentPeriod] -= (*this->Data).GetRockTonnageOfMineBlock(*blockSetIterator);
		(*(*this->Data).GetMiningTonnageOfPeriod())[targetPeriod] += (*this->Data).GetRockTonnageOfMineBlock(*blockSetIterator);
	}

	//Update ExpectedMiningCost and ExpectedMiningPrice
	for (blockSetIterator = transferredBlocks.begin(); blockSetIterator != transferredBlocks.end(); ++blockSetIterator){
		(*(*this->Data).GetExpectedMiningCost()) += (*blockSetIterator)->ExpectedCostOfMiningBlockInPeriod[targetPeriod] 
								- (*blockSetIterator)->ExpectedCostOfMiningBlockInPeriod[currentPeriod];
		//(*(*this->Data).GetExpectedMiningPrice()) += (*blockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[targetPeriod] - (*blockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[currentPeriod];
	}

	MineBlockSet Empty;
	(*this->ProcessingOptimizerInstance).Execute(currentPeriod, transferredBlocks, targetPeriod, Empty);
	/*for (std::vector<ProcessingOptimizer*>::iterator processingOptimizerIterator = processingOptimizerInstanceVector.begin(); processingOptimizerIterator != processingOptimizerInstanceVector.end(); processingOptimizerIterator++)
		(*processingOptimizerIterator)->Execute(currentPeriod, transferredBlocks, targetPeriod, Empty);*/
	//processingOptimizerInstance.Execute(currentPeriod, transferredBlocks, targetPeriod, Empty);
}

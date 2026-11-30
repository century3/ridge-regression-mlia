'''
Created on Jan 8, 2011

@author: Peter
'''
import os
from numpy import *

mat = asmatrix  # numpy.mat was removed in NumPy 2.0; asmatrix is the same function

def loadDataSet(fileName):      #general function to parse tab -delimited floats
    if not os.path.exists(fileName):  # not in the working directory: look next to this script
        fileName = os.path.join(os.path.dirname(os.path.abspath(__file__)), fileName)
    numFeat = len(open(fileName).readline().split('\t')) - 1 #get number of fields 
    dataMat = []; labelMat = []
    fr = open(fileName)
    for line in fr.readlines():
        lineArr =[]
        curLine = line.strip().split('\t')
        for i in range(numFeat):
            lineArr.append(float(curLine[i]))
        dataMat.append(lineArr)
        labelMat.append(float(curLine[-1]))
    return dataMat,labelMat

def standRegres(xArr,yArr):
    xMat = mat(xArr); yMat = mat(yArr).T
    xTx = xMat.T*xMat
    if linalg.det(xTx) == 0.0:
        print("This matrix is singular, cannot do inverse")
        return
    ws = xTx.I * (xMat.T*yMat)
    return ws

def lwlr(testPoint,xArr,yArr,k=1.0):
    xMat = mat(xArr); yMat = mat(yArr).T
    m = shape(xMat)[0]
    weights = mat(eye((m)))
    for j in range(m):                      #next 2 lines create weights matrix
        diffMat = testPoint - xMat[j,:]     #
        weights[j,j] = exp(diffMat*diffMat.T/(-2.0*k**2)).item()  #1x1 matrix -> float (required by NumPy 2)
    xTx = xMat.T * (weights * xMat)
    if linalg.det(xTx) == 0.0:
        print("This matrix is singular, cannot do inverse")
        return
    ws = xTx.I * (xMat.T * (weights * yMat))
    return testPoint * ws

def lwlrTest(testArr,xArr,yArr,k=1.0):  #loops over all the data points and applies lwlr to each one
    m = shape(testArr)[0]
    yHat = zeros(m)
    for i in range(m):
        yHat[i] = lwlr(testArr[i],xArr,yArr,k).item()
    return yHat

def lwlrTestPlot(xArr,yArr,k=1.0):  #same thing as lwlrTest except it sorts X first
    yHat = zeros(shape(yArr))       #easier for plotting
    xCopy = mat(xArr)
    xCopy.sort(0)
    for i in range(shape(xArr)[0]):
        yHat[i] = lwlr(xCopy[i],xArr,yArr,k).item()
    return yHat,xCopy

def rssError(yArr,yHatArr): #yArr and yHatArr both need to be arrays
    return ((yArr-yHatArr)**2).sum()

def ridgeRegres(xMat,yMat,lam=0.2):
    xTx = xMat.T*xMat
    denom = xTx + eye(shape(xMat)[1])*lam
    if linalg.det(denom) == 0.0:
        print("This matrix is singular, cannot do inverse")
        return
    ws = denom.I * (xMat.T*yMat)
    return ws
    
def ridgeTest(xArr,yArr):
    xMat = mat(xArr); yMat=mat(yArr).T
    yMean = mean(yMat,0)
    yMat = yMat - yMean     #to eliminate X0 take mean off of Y
    #regularize X's
    xMeans = mean(xMat,0)   #calc mean then subtract it off
    xVar = var(xMat,0)      #calc variance of Xi then divide by it
    xMat = (xMat - xMeans)/xVar
    numTestPts = 30
    wMat = zeros((numTestPts,shape(xMat)[1]))
    for i in range(numTestPts):
        ws = ridgeRegres(xMat,yMat,exp(i-10))
        wMat[i,:]=ws.T
    return wMat

def regularize(xMat):#regularize by columns
    inMat = xMat.copy()
    inMeans = mean(inMat,0)   #calc mean then subtract it off
    inVar = var(inMat,0)      #calc variance of Xi then divide by it
    inMat = (inMat - inMeans)/inVar
    return inMat

def stageWise(xArr,yArr,eps=0.01,numIt=100):
    xMat = mat(xArr); yMat=mat(yArr).T
    yMean = mean(yMat,0)
    yMat = yMat - yMean     #can also regularize ys but will get smaller coef
    xMat = regularize(xMat)
    m,n=shape(xMat)
    returnMat = zeros((numIt,n)) #testing code remove
    ws = zeros((n,1)); wsTest = ws.copy(); wsMax = ws.copy()
    for i in range(numIt):
        print(ws.T)
        lowestError = inf; 
        for j in range(n):
            for sign in [-1,1]:
                wsTest = ws.copy()
                wsTest[j] += eps*sign
                yTest = xMat*wsTest
                rssE = rssError(yMat.A,yTest.A)
                if rssE < lowestError:
                    lowestError = rssE
                    wsMax = wsTest
        ws = wsMax.copy()
        returnMat[i,:]=ws.T
    return returnMat

#def scrapePage(inFile,outFile,yr,numPce,origPrc):
#    from BeautifulSoup import BeautifulSoup
#    fr = open(inFile); fw=open(outFile,'a') #a is append mode writing
#    soup = BeautifulSoup(fr.read())
#    i=1
#    currentRow = soup.findAll('table', r="%d" % i)
#    while(len(currentRow)!=0):
#        title = currentRow[0].findAll('a')[1].text
#        lwrTitle = title.lower()
#        if (lwrTitle.find('new') > -1) or (lwrTitle.find('nisb') > -1):
#            newFlag = 1.0
#        else:
#            newFlag = 0.0
#        soldUnicde = currentRow[0].findAll('td')[3].findAll('span')
#        if len(soldUnicde)==0:
#            print "item #%d did not sell" % i
#        else:
#            soldPrice = currentRow[0].findAll('td')[4]
#            priceStr = soldPrice.text
#            priceStr = priceStr.replace('$','') #strips out $
#            priceStr = priceStr.replace(',','') #strips out ,
#            if len(soldPrice)>1:
#                priceStr = priceStr.replace('Free shipping', '') #strips out Free Shipping
#            print "%s\t%d\t%s" % (priceStr,newFlag,title)
#            fw.write("%d\t%d\t%d\t%f\t%s\n" % (yr,numPce,newFlag,origPrc,priceStr))
#        i += 1
#        currentRow = soup.findAll('table', r="%d" % i)
#    fw.close()
    
def searchForSet(retX, retY, setNum, yr, numPce, origPrc):
    #the Google Shopping API used in the book was shut down, so parse the saved pages in setHtml/ instead
    from bs4 import BeautifulSoup
    inFile = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'setHtml', 'lego%d.html' % setNum)
    with open(inFile, encoding='utf-8') as fr:
        soup = BeautifulSoup(fr.read(), 'html.parser')
    i = 1
    currentRow = soup.find_all('table', r="%d" % i)
    while len(currentRow) != 0:
        title = currentRow[0].find_all('a')[1].text
        lwrTitle = title.lower()
        if (lwrTitle.find('new') > -1) or (lwrTitle.find('nisb') > -1):
            newFlag = 1
        else:
            newFlag = 0
        soldUnicde = currentRow[0].find_all('td')[3].find_all('span')
        if len(soldUnicde) == 0:
            print("item #%d did not sell" % i)
        else:
            priceStr = currentRow[0].find_all('td')[4].text
            priceStr = priceStr.replace('$', '').replace(',', '').replace('Free shipping', '').strip()
            sellingPrice = float(priceStr)
            if sellingPrice > origPrc * 0.5:    #filter out incomplete sets
                print("%d\t%d\t%d\t%f\t%f" % (yr, numPce, newFlag, origPrc, sellingPrice))
                retX.append([yr, numPce, newFlag, origPrc])
                retY.append(sellingPrice)
        i += 1
        currentRow = soup.find_all('table', r="%d" % i)
    
def setDataCollect(retX, retY):
    searchForSet(retX, retY, 8288, 2006, 800, 49.99)
    searchForSet(retX, retY, 10030, 2002, 3096, 269.99)
    searchForSet(retX, retY, 10179, 2007, 5195, 499.99)
    searchForSet(retX, retY, 10181, 2007, 3428, 199.99)
    searchForSet(retX, retY, 10189, 2008, 5922, 299.99)
    searchForSet(retX, retY, 10196, 2009, 3263, 249.99)
    
def crossValidation(xArr,yArr,numVal=10):
    m = len(yArr)                           
    indexList = list(range(m))   #range objects are immutable in Python 3 and cannot be shuffled
    errorMat = zeros((numVal,30))#create error mat 30columns numVal rows
    for i in range(numVal):
        trainX=[]; trainY=[]
        testX = []; testY = []
        random.shuffle(indexList)
        for j in range(m):#create training set based on first 90% of values in indexList
            if j < m*0.9: 
                trainX.append(xArr[indexList[j]])
                trainY.append(yArr[indexList[j]])
            else:
                testX.append(xArr[indexList[j]])
                testY.append(yArr[indexList[j]])
        wMat = ridgeTest(trainX,trainY)    #get 30 weight vectors from ridge
        for k in range(30):#loop over all of the ridge estimates
            matTestX = mat(testX); matTrainX=mat(trainX)
            meanTrain = mean(matTrainX,0)
            varTrain = var(matTrainX,0)
            matTestX = (matTestX-meanTrain)/varTrain #regularize test with training params
            yEst = matTestX * mat(wMat[k,:]).T + mean(trainY)#test ridge results and store
            errorMat[i,k]=rssError(yEst.T.A,array(testY))
            #print errorMat[i,k]
    meanErrors = mean(errorMat,0)#calc avg performance of the different ridge weight vectors
    minMean = float(min(meanErrors))
    bestWeights = wMat[nonzero(meanErrors==minMean)]
    #can unregularize to get model
    #when we regularized we wrote Xreg = (x-meanX)/var(x)
    #we can now write in terms of x not Xreg:  x*w/var(x) - meanX/var(x) +meanY
    xMat = mat(xArr); yMat=mat(yArr).T
    meanX = mean(xMat,0); varX = var(xMat,0)
    unReg = bestWeights/varX
    print("the best model from Ridge Regression is:\n",unReg)
    print("with constant term: ",-1*sum(multiply(meanX,unReg)) + mean(yMat))

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    # xArr, yArr = loadDataSet('ex0.txt')   #column 0 is the constant 1.0 (intercept), column 1 is x
    # ws = standRegres(xArr, yArr)
    # print("ws =", ws.T, " ->  y = %.4f + %.4f * x" % (ws[0,0], ws[1,0]))
    # xMat = mat(xArr); yMat = mat(yArr)
    # yHat = xMat * ws
    # print("correlation between yHat and y:", corrcoef(yHat.T, yMat)[0,1])

    # fig = plt.figure()
    # ax = fig.add_subplot(111)
    # ax.scatter(xMat[:,1].flatten().A[0], yMat.T[:,0].flatten().A[0], s=10, label='data')
    # xCopy = xMat.copy()
    # xCopy.sort(0)   #sort by x so the line is drawn left to right
    # ax.plot(xCopy[:,1].A1, (xCopy*ws).A1, c='r', label='y = %.3f + %.3f x' % (ws[0,0], ws[1,0]))
    # ax.set_xlabel('x'); ax.set_ylabel('y')
    # ax.set_title('Standard linear regression on ex0.txt')
    # ax.legend()

    # #locally weighted linear regression with three kernel widths
    # yArrA = array(yArr)
    # xVals = xMat[:,1].A1
    # srtInd = xVals.argsort()   #lwlrTest keeps the input order; sort by x for plotting
    # #hold-out check: fit on every other point (sorted by x), predict the rest
    # trainInd = srtInd[0::2]; testInd = srtInd[1::2]
    # xTrain = [xArr[i] for i in trainInd]; yTrain = [yArr[i] for i in trainInd]
    # xTest = [xArr[i] for i in testInd]
    # print("\n%-7s %10s %10s %14s" % ("k", "train RSS", "corr", "hold-out RSS"))
    # print("%-7s %10.4f %10.4f %14s" % ("stand", rssError(yArrA, yHat.A1), corrcoef(yHat.T, yMat)[0,1], "-"))
    # fig2, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    # for ax, k in zip(axes, [1.0, 0.01, 0.003]):
    #     yHatK = lwlrTest(xArr, xArr, yArr, k)
    #     yTestK = lwlrTest(xTest, xTrain, yTrain, k)
    #     trainRSS = rssError(yArrA, yHatK)
    #     testRSS = rssError(yArrA[testInd], yTestK)
    #     corrK = corrcoef(yHatK, yArrA)[0,1]
    #     print("%-7g %10.4f %10.4f %14.4f" % (k, trainRSS, corrK, testRSS))
    #     ax.scatter(xVals, yArrA, s=8, c='gray', alpha=0.6, label='data')
    #     ax.plot(xVals[srtInd], yHatK[srtInd], c='r', lw=1.5, label='lwlr fit')
    #     ax.set_title('k = %g\ntrain RSS = %.3f, hold-out RSS = %.3f' % (k, trainRSS, testRSS))
    #     ax.set_xlabel('x')
    #     ax.legend(loc='upper left')
    # axes[0].set_ylabel('y')
    # fig2.suptitle('Locally weighted linear regression on ex0.txt')
    # fig2.tight_layout()

    # #forward stagewise regression on abalone.txt: eps=0.005, 1000 iterations
    # abX, abY = loadDataSet('abalone.txt')
    # stageWeights = stageWise(abX, abY, 0.005, 1000)
    # print("\nstageWise (eps=0.005, numIt=1000) final weights:\n", stageWeights[-1])
    # #compare with least squares on the same regularized data
    # xReg = regularize(mat(abX)); yReg = array(abY) - mean(abY)
    # print("least squares weights on regularized data:\n", standRegres(xReg, yReg).T)
    # fig3 = plt.figure()
    # ax3 = fig3.add_subplot(111)
    # ax3.plot(stageWeights)
    # ax3.set_xlabel('iteration'); ax3.set_ylabel('weight')
    # ax3.set_title('Forward stagewise regression on abalone.txt (eps=0.005)')
    # plt.show()

    lgx = [] ; lgy = []
    setDataCollect(lgx, lgy)
    print(lgx)
    print(lgy)
    ws = standRegres(lgx, lgy)
    print(ws)
    crossValidation(lgx, lgy, 10)
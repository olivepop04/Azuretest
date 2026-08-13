// 1. 외부 라이브러리 불러오기 (Hugging Face의 WebAssembly AI 모델 엔진)
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.8.0';

// 브라우저에서 모델을 직접 다운로드하고 실행하도록 환경 설정
env.allowLocalModels = false;

// 2. HTML 문서의 요소들을 자바스크립트로 가져오기 (제어하기 위해)
const fileInput = document.getElementById('fileInput');
const preview = document.getElementById('preview');
const uploadText = document.getElementById('uploadText');
const analyzeBtn = document.getElementById('analyzeBtn');
const barsContainer = document.getElementById('bars');
const descContainer = document.getElementById('description');

// 전역 변수 선언
let imageClassifier; // AI 모델을 담아둘 공간
let imageURL = null; // 업로드된 이미지의 임시 주소

// 3. AI 모델 로딩 함수 (비동기 처리: async/await)
async function initModel() {
    try {
        // 구글의 이미지 분류 모델을 브라우저 메모리로 불러옵니다.
        // 용량이 있어 수 초~수십 초가 걸릴 수 있습니다.
        imageClassifier = await pipeline('image-classification', 'Xenova/vit-base-patch16-224');
        analyzeBtn.textContent = "이미지 분석"; // 로딩 완료 후 버튼 글자 변경
    } catch (error) {
        console.error("모델 로딩 에러:", error);
        analyzeBtn.textContent = "모델 로드 실패";
    }
}

// 웹페이지가 열리자마자 백그라운드에서 모델 다운로드를 시작합니다.
initModel();

// 4. 이미지 파일 선택 시 미리보기 보여주기
fileInput.addEventListener('change', (event) => {
    const file = event.target.files[0]; // 사용자가 선택한 첫 번째 파일
    
    if (file) {
        // 브라우저 안에서만 유효한 임시 이미지 URL 생성
        imageURL = URL.createObjectURL(file); 
        
        // HTML 요소들의 상태 업데이트
        preview.src = imageURL;
        preview.style.display = 'block'; // 이미지 보이기
        uploadText.style.display = 'none'; // '업로드' 글자 숨기기
        
        // 모델이 이미 켜져(로드되어) 있다면, 분석 버튼 클릭을 허용함
        if(imageClassifier) analyzeBtn.disabled = false;
    }
});

// 5. 분석 버튼 클릭 시 AI 추론 실행
analyzeBtn.addEventListener('click', async () => {
    // 이미지를 올리지 않았거나 모델 로딩이 덜 끝났다면 작동 중지
    if (!imageURL || !imageClassifier) return;
    
    // 분석 중일 때 사용자가 버튼을 또 누르지 못하도록 막고 UI 초기화
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "분석 중...";
    barsContainer.innerHTML = '';
    descContainer.style.display = 'none';

    try {
        // AI 모델에 이미지를 전달하고 분석을 요청합니다. (topk: 5는 1~5위까지 결과를 달라는 뜻)
        const results = await imageClassifier(imageURL, { topk: 5 });
        
        // 반복문(forEach)을 돌며 확률 그래프 HTML을 동적으로 생성
        results.forEach(res => {
            const percentage = (res.score * 100).toFixed(1); // 소수점 첫째 자리까지만 표시 (예: 99.9)
            
            // 기존 내용을 유지하면서 문자열 형태의 HTML을 계속 이어붙임(+=)
            barsContainer.innerHTML += `
                <div class="bar-container">
                    <div class="bar-label" title="${res.label}">${res.label}</div>
                    <div class="bar-wrapper">
                        <div class="bar-fill" style="width: ${percentage}%"></div>
                    </div>
                    <div class="bar-score">${percentage}%</div>
                </div>
            `;
        });

        // 가장 확률이 높은 1위(인덱스 0) 레이블 추출
        const topLabel = results[0].label;
        
        // 요약 설명 HTML 업데이트 및 화면에 표시
        descContainer.innerHTML = `이 이미지는 높은 확률로 <strong>'${topLabel}'</strong> 과(와) 관련이 있어 보입니다.`;
        descContainer.style.display = 'block';

    } catch (error) {
        console.error("분석 중 오류 발생:", error);
        barsContainer.innerHTML = "<span style='color:red;'>분석 중 오류가 발생했습니다.</span>";
    } finally {
        // 분석 성공 여부와 상관없이 무조건 마지막에 실행됨 (버튼 상태 원상복구)
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "이미지 분석";
    }
});

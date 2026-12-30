// Screen text that only the app needs. Order: English, Telugu, Hindi.
import { STR, translator } from '../shared/i18n.js'

Object.assign(STR, {
  'login.title': ['Who are you?', 'మీరు ఎవరు?', 'आप कौन हैं?'],
  'login.phone': ['Phone number', 'ఫోన్ నంబర్', 'फ़ोन नंबर'],
  'login.pin': ['PIN', 'పిన్', 'पिन'],
  'login.id': ['User ID', 'యూజర్ ఐడీ', 'यूज़र आईडी'],
  'login.go': ['Log in', 'లాగిన్', 'लॉग इन'],
  'login.demo': ['Fill demo login', 'డెమో లాగిన్ నింపండి', 'डेमो लॉगिन भरें'],
  'role.farmer': ['Farmer', 'రైతు', 'किसान'],
  'role.volunteer': ['Field volunteer', 'గ్రామ వాలంటీర్', 'ग्राम स्वयंसेवक'],
  'role.officer': ['Agriculture officer', 'వ్యవసాయ అధికారి', 'कृषि अधिकारी'],
  'role.buyer': ['Buyer', 'కొనుగోలుదారు', 'खरीदार'],
  'role.admin': ['Admin', 'అడ్మిన్', 'एडमिन'],
  'village.title': ['My village', 'నా గ్రామం', 'मेरा गाँव'],
  'check.again': ['Take another photo', 'మరో ఫోటో తీయండి', 'दूसरी फ़ोटो लें'],
  'check.failed': ['The AI could not start on this phone', 'ఈ ఫోన్‌లో AI ప్రారంభం కాలేదు', 'इस फ़ोन पर AI शुरू नहीं हो सका'],
  'leaf.samples': ['Sample photos from public research collections', 'బహిరంగ పరిశోధన సేకరణల నమూనా ఫోటోలు', 'सार्वजनिक शोध संग्रह की नमूना फ़ोटो'],
  'leaf.onDevice': ['Checked on this phone in {s} seconds', 'ఈ ఫోన్‌లోనే {s} సెకన్లలో పరిశీలించబడింది', 'इसी फ़ोन पर {s} सेकंड में जाँचा गया'],
  'khata.empty': ['Write down what you spend. Sales are added by themselves.', 'మీ ఖర్చులు రాయండి. అమ్మకాలు వాటంతట అవే చేరతాయి.', 'अपने खर्च लिखें। बिक्री अपने आप जुड़ती है।'],
  'share.day': ['Day', 'రోజు', 'दिन'],
  'pass.check': ['Check the records', 'రికార్డులు సరిచూడండి', 'रिकॉर्ड जाँचें'],
  'pass.ok': ['Records unchanged', 'రికార్డులు మారలేదు', 'रिकॉर्ड बदले नहीं गए'],
  'pass.bad': ['Records do not match', 'రికార్డులు సరిపోలడం లేదు', 'रिकॉर्ड मेल नहीं खाते'],
  'pass.records': ['{n} field records are sealed with this lot', 'ఈ లాట్‌తో {n} పొలం రికార్డులు భద్రపరచబడ్డాయి', 'इस लॉट के साथ {n} खेत रिकॉर्ड सील हैं'],
  'pass.fingerprint': ['Record fingerprint', 'రికార్డు గుర్తు', 'रिकॉर्ड पहचान'],
  'none': ['Nothing yet', 'ఇంకా ఏమీ లేదు', 'अभी कुछ नहीं'],
  'mic.none': ['Voice typing is not available in this browser', 'ఈ బ్రౌజర్‌లో మాట ద్వారా టైప్ చేయలేరు', 'इस ब्राउज़र में बोलकर लिखना उपलब्ध नहीं'],
  'listen.read': ['No voice on this device for this language, so the words move along instead', 'ఈ పరికరంలో ఈ భాష గొంతు లేదు, కాబట్టి అక్షరాలు కదులుతాయి', 'इस भाषा की आवाज़ इस डिवाइस पर नहीं है, इसलिए शब्द आगे बढ़ते हैं'],
})

export const useT = translator
